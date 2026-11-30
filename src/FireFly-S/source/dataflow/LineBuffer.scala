import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

trait LineBufferInterface[T <: Data]{
  def push          : Stream[T]
  def pop           : Stream[T]
}

// input  <-> (fMap.num, fMap.height, fMap.width, tileCi, step)
// output <-> (fMap.num, fMap.height, fMap.width, repeat, step, kernel.height, kernel.width, tileCi)
object LineBuffer{
  def apply[T <: Data](input: Stream[T],
                       inFMap: FMap,
                       kernel: Kernel,
                       depth: BitCount = 0 bits,
                       step: Int = 1,
                       tile: Int = 1,
                       repeat: Int = 1) = {
    val lineBuffer = new LineBuffer(
      input.payloadType,
      inFMap,
      kernel,
      depth,
      step,
      tile,
      repeat
    )
    input >> lineBuffer.io.push
    lineBuffer.io.pop
  }
}

/**
 * Fully redesigned allowing improved timing closure.
 * @param dataType The dataType of input
 * @param depth The depth of fifo
 * @param inFMap The shape of input feature map
 * @param kernel The shape of kernel
 * @param step The number of time steps
 * @param tile The number of tile channels
 * @param repeat The repeat times of kernel * step * tile area
 */
class LineBuffer[T <: Data](val dataType: HardType[T],
                            val inFMap: FMap,
                            val kernel: Kernel,
                            val depth: BitCount = 0 bits,
                            val step: Int = 1,
                            val tile: Int = 1,
                            val repeat: Int = 0) extends Component {
  val noRepeat = (repeat == 0 || repeat == 1).toInt
  val autoDepth = if (depth.value == 0) BitCount(max(1, log2Up(tile *
    (((kernel.height - 1) * inFMap.width + kernel.width) * step - noRepeat)))) else depth
  require(inFMap.width >= kernel.width && inFMap.height >= kernel.height)
  require(autoDepth.value >= 1 && step >= 1 && tile >= 1 && repeat >= 0)
  require(autoDepth.value >= max(1, log2Up(tile *
    (((kernel.height - 1) * inFMap.width + kernel.width) * step - noRepeat))))

  val io = new Bundle with LineBufferInterface[T]{
    val push = slave Stream (dataType)
    val pop = master Stream (dataType)
  }

  case class CounterUpDownFMax(states : BigInt, init : BigInt) extends Area{
    val incr, decr = Bool()
    val value = Reg(UInt(log2Up(states) bits)) init(init)
    val plusOne = KeepAttribute(value + 1)
    val minusOne = KeepAttribute(value - 1)
    val valueNext = Mux(incr, plusOne, minusOne)
    when(incr =/= decr){
      value := valueNext
    }
  }

  def mod(n: Int, m: Int): Int = (n % m + m) % m

  val ramDepth = 1 << autoDepth.value
  val ptrDepth = 1 << (autoDepth.value + 1)
  val minBufferLength = (((kernel.height - 1) * inFMap.width + kernel.width - noRepeat) * step + noRepeat) * tile
  val subMinBufferLength = ((kernel.height - 1) * inFMap.width + kernel.width) * step * tile
  val outFMap = FMap(inFMap.width - kernel.width + 1, inFMap.height - kernel.height + 1)

  val logic = new Area {
    val ram = Mem(dataType, Seq.fill(ramDepth)(io.push.payload.getZero))

    val ptr = new Area{
      val doPush = Bool()
      val doBufferPop = Bool()
      val nFull, nEmpty = Bool()
      val push = UpCounter(log2Up(ptrDepth) bits, doPush)

      // (Re, Ts, Ky, Kx, Ti)
      val initTi = (0 to 4).map(_ % tile)
      val initKx = (0 to 4).map(_ % (kernel.width * tile) / tile)
      val initKy = (0 to 4).map(_ % (kernel.area * tile) / (kernel.width * tile))
      val initTs = (0 to 4).map(_ % (step * kernel.area * tile) / (kernel.area * tile))
      val initRe = (0 to 4).map(_ % (repeat * step * kernel.area * tile) / (step * kernel.area * tile))

      val initFn = (0 to 4).map(_ / repeat / tile / kernel.area / step / outFMap.area)
      val initFx = (0 to 4).map(_ / repeat / tile / kernel.area / step % outFMap.area % outFMap.width)
      val initFy = (0 to 4).map(_ / repeat / tile / kernel.area / step % outFMap.area / outFMap.width)

      val initZeroTi = initTi.map(_ == 0)
      val initZeroKx = initKx.map(_ == 0)
      val initZeroKy = initKy.map(_ == 0)
      val initLastTi = initTi.map(_ == tile - 1)
      val initLastKx = initKx.map(_ == kernel.width - 1)
      val initLastKy = initKy.map(_ == kernel.height - 1)
      val initLastTs = initTs.map(_ == step - 1)
      val initLastRe = initRe.map(_ == repeat - 1)
      val initLastFx = initFx.map(_ == outFMap.width - 1)
      val initLastFy = initFy.map(_ == outFMap.height - 1)

      val initAnd1Ts = (0 to 4).map(i =>
        (i + kernel.area * tile) % (step * kernel.area * tile) / (kernel.area * tile))
      val initAnd1Re = (0 to 4).map(i =>
        (i + kernel.area * tile) % (repeat * step * kernel.area * tile) / (step * kernel.area * tile))
      val initAnd1Fn = (0 to 4).map(i =>
        (i + kernel.area * tile) / repeat / tile / kernel.area / step / outFMap.area)
      val initAnd1Fx = (0 to 4).map(i =>
        (i + kernel.area * tile) / repeat / tile / kernel.area / step % outFMap.area % outFMap.width)
      val initAnd1Fy = (0 to 4).map(i =>
        (i + kernel.area * tile) / repeat / tile / kernel.area / step % outFMap.area / outFMap.width)

      val initBAddrNext = ((initAnd1Fn(4) * inFMap.area +
        initAnd1Fy(4) * inFMap.width + initAnd1Fx(4)) * step * tile) % ptrDepth
      val initBAddr = ((initFn(4) * inFMap.area +
        initFy(4) * inFMap.width + initFx(4)) * step * tile) % ptrDepth

      val initLastTiKxKy = (3 to 0 by -1).map(i => initLastTi(i) && initLastKx(i) && initLastKy(i))
      val initDoPopCond = (3 to 0 by -1).map(i =>
        initLastRe(i) && (initLastTs(i) && (initZeroKx(i) && initZeroKy(i) || (initLastFx(i) &&
          (initLastFy(i) || initZeroKy(i)))) || (initZeroKx(i) && initZeroKy(i) && initZeroTi(i))))
      //   (initLastFx(i) && initLastTs(i) && (initLastFy(i) || initZeroKy(i)))))

      val initRAddr = (3 to 0 by -1).map(i =>
        (((initFn(i) * inFMap.area + (initFy(i) + initKy(i)) * inFMap.width +
          initFx(i) + initKx(i)) * tile + initTi(i)) * step + initTs(i)) % ptrDepth)
      val initRAddrDiff = (3 to 0 by -1).map(i =>
        if (i == 0) 1 else mod(initRAddr.reverse(i) - initRAddr.reverse(i - 1), ptrDepth))

      val initEmptyTrackerDiff = (2 to 0 by -1).map(i =>
        if (i == 0 || initLastTiKxKy.reverse(i - 1)) 1 else initRAddrDiff.reverse(i))

      val tiCnt = UpCounter(tile, doBufferPop) init (initTi(4))
      val kxCnt = UpCounter(kernel.width, tiCnt.willOverflow) init (initKx(4))
      val kyCnt = UpCounter(kernel.height, kxCnt.willOverflow) init (initKy(4))

      val pre4ZeroKxKy = RegNextWhen(kxCnt.willOverflowIfEna & kyCnt.willOverflowIfEna,
        kxCnt.willEnable, Bool(initZeroKx(4) && initZeroKy(4)))
      val lastTiKxKy = HistoryInit(tiCnt.willOverflowIfEna & kxCnt.willOverflowIfEna & kyCnt.willOverflowIfEna,
        5, tiCnt.willEnable, null, initLastTiKxKy.map(Bool(_)))
      val pre4ZeroTiKxKy = lastTiKxKy.tail.head
      val pre4ZeroKy = RegNextWhen(kyCnt.willOverflowIfEna, kyCnt.willEnable, Bool(initZeroKy(4)))

      val tsCnt = UpCounter(step, kyCnt.willOverflow) init (initAnd1Ts(4))
      val reCnt = UpCounter(repeat, tsCnt.willOverflow) init (initAnd1Re(4))
      val fxCnt = UpCounter(outFMap.width, reCnt.willOverflow) init (initAnd1Fx(4))
      val fyCnt = UpCounter(outFMap.height, fxCnt.willOverflow) init (initAnd1Fy(4))

      val initKAddr = ((initKy(4) * inFMap.width + initKx(4)) * tile + initTi(4)) * step + initTs(4)
      val kAddr = RegInit(U(initKAddr, max(1, log2Up(subMinBufferLength)) bits))
      val initEmptyTrackerDupDiff = initRAddrDiff.init.last
      val emptyTrackerDupDiff = RegInit(U(initEmptyTrackerDupDiff, max(1, log2Up(minBufferLength)) bits))
      when (tiCnt.willEnable) {
        kAddr := kAddr + step
        if (kernel.height == 1) {
          when (kyCnt.willEnable) {
            kAddr := tsCnt.resized
          }
        } else {
          when (kyCnt.willEnable) {
            kAddr := kAddr + (inFMap.width - kernel.width) * tile * step + step - 1 + 1
            when (kyCnt.willOverflowIfEna) {
              kAddr := tsCnt.resized
            }
          }
        }
      }

      val pre4LastTs = RegNextWhen(tsCnt.willOverflowIfEna, tsCnt.willEnable, Bool(initLastTs(4)))
      val pre4LastRe = RegNextWhen(reCnt.willOverflowIfEna, tsCnt.willEnable, Bool(initLastRe(4)))
      val pre4LastFx = RegNextWhen(fxCnt.willOverflowIfEna, tsCnt.willEnable, Bool(initLastFx(4)))
      val pre4LastFy = RegNextWhen(fyCnt.willOverflowIfEna, tsCnt.willEnable, Bool(initLastFy(4)))
      val doPopCond = HistoryInit(pre4LastRe & (pre4LastTs & (pre4ZeroKxKy | (pre4LastFx &
        (pre4LastFy | pre4ZeroKy))) | pre4ZeroTiKxKy), 5, tiCnt.willEnable, null, initDoPopCond.map(Bool(_)))
      val doPopCondReg = Reg(Bool())

      val bAddrNext = RegInit(U(initBAddrNext, log2Up(ptrDepth) bits))
      val bAddr = RegNextWhen(bAddrNext, tsCnt.willEnable, U(initBAddr))
      when (fxCnt.willEnable) {
        bAddrNext := bAddrNext + step * tile
        when(fyCnt.willEnable) {
          bAddrNext := bAddrNext + kernel.width * step * tile
          when(fyCnt.willOverflowIfEna) {
            bAddrNext := bAddrNext + ((kernel.height - 1) * inFMap.width + kernel.width) * step * tile
          }
        }
      }

      val rAddr = HistoryInit(bAddr + kAddr, 5, tiCnt.willEnable, null, initRAddr.map(U(_)))
      val rAddrDiff = HistoryInit(rAddr(0) - rAddr(1), 5, tiCnt.willEnable, null, initRAddrDiff.map(U(_)))

      val emptyTrackerDiff = HistoryInit(Mux(lastTiKxKy.tail.tail.head, U(1), rAddrDiff.tail.head),
        4, tiCnt.willEnable, null, initEmptyTrackerDiff.map(U(_)))
      val emptyTrackerDiffReg = Reg(cloneOf(emptyTrackerDiff.last))

      val pre1PopNum = RegNextWhen(Mux(doPopCond.tail.tail.head, emptyTrackerDiff.tail.head, U(0)),
        tiCnt.willEnable, U(initDoPopCond.tail.tail.head.toInt * initEmptyTrackerDiff.init.last))
      val deltaEmptyTrackerDupDiff = RegNextWhen(rAddrDiff.tail.head - pre1PopNum,
        tiCnt.willEnable, U(initRAddrDiff.tail.head - initDoPopCond.last.toInt))

      when(tiCnt.willEnable) {
        emptyTrackerDupDiff := (emptyTrackerDupDiff + deltaEmptyTrackerDupDiff).resized
      }

      val arb = new Area {
        val fMax = new Area {
          val emptyTracker = UpCounter(ptrDepth, doPush) init ramDepth - 1
          when (doPopCond.last & doBufferPop) {
            emptyTracker.value := emptyTracker.valueNext - emptyTrackerDiff.last
          }
          val emptyTrackerDup = UpCounter(ptrDepth, doPush) init ramDepth - 1
          when(doBufferPop) {
            emptyTrackerDup.value := emptyTracker.valueNext - emptyTrackerDupDiff
          }
          nEmpty := emptyTrackerDup.value.msb

          val fullTracker = DownCounter(ptrDepth, io.push.fire) init ptrDepth - 1
          when(io.pop.fire & doPopCondReg) {
            fullTracker.value := fullTracker.valueNext + emptyTrackerDiffReg
          }
          nFull := fullTracker.value.msb
        }
      }
    }

    val push = new Area {
      io.push.ready := ptr.nFull
      ptr.doPush := io.push.fire
      val onRam = new Area {
        val write = ram.writePort()
        write.valid := io.push.fire
        write.address := ptr.push.resized
        write.data := io.push.payload
      }
    }

    val pop = new Area{
      val addressGen = Stream(UInt(autoDepth.value bits))
      addressGen.valid := ptr.nEmpty
      addressGen.payload := ptr.rAddr.last.resized
      ptr.doBufferPop := addressGen.fire

      val sync = new Area{
        val readArbitration = addressGen.m2sPipe()
        when (addressGen.ready) {
          ptr.doPopCondReg := ptr.doPopCond.last
          ptr.emptyTrackerDiffReg := ptr.emptyTrackerDiff.last
        }
        val readPort = ram.readSyncPort
        readPort.cmd := addressGen.toFlowFire
        io.pop << MemM2sPipe(readArbitration.translateWith(readPort.rsp))
      }
    }
  }
}