import spinal.core._
import spinal.lib._
import SparseNNUtils._

import scala.annotation.tailrec
import scala.math._
import scala.language.postfixOps

case class MAAJoinPort(andDataWidth: Int, maskDataWidth: Int, maskCountWidth: Int) extends Bundle() {
  val andData = Bits(andDataWidth bits)
  val maskData = Bits(maskDataWidth bits)
  val maskCount = UInt(maskCountWidth bits)
  val cycLen = CounterFlag()
  val cycPrd = CounterFlag()
  val cycCnt = CounterFlag()
}

object MAAJoinPort{
  def apply(mAAGetMaskDataPort: MAAGetMaskDataPort, maskCount: UInt, andData: Bits): MAAJoinPort = {
    val mAAJoinPort = new MAAJoinPort(widthOf(andData), widthOf(mAAGetMaskDataPort.maskData), widthOf(maskCount))
    mAAJoinPort.cycPrd := mAAGetMaskDataPort.cycPrd
    mAAJoinPort.cycCnt := mAAGetMaskDataPort.cycCnt
    mAAJoinPort.maskData := mAAGetMaskDataPort.maskData
    mAAJoinPort.maskCount := maskCount
    mAAJoinPort.andData := andData
    mAAJoinPort
  }
}

case class MAAZeroDetPort(andDataWidth: Int, andCountWidth: Int,
                          maskDataWidth: Int, maskCountWidth: Int) extends Bundle {
  val notZero = Bool()
  val andData = Bits(andDataWidth bits)
  val andCount = UInt(andCountWidth bits)
  val maskData = Bits(maskDataWidth bits)
  val maskCount = UInt(maskCountWidth bits)
  val cycPrd = CounterFlag()
  val cycCnt = CounterFlag()
}

object MAAZeroDetPort{
  def apply(mAAJoinPort: MAAJoinPort, notZero: Bool, andCount: UInt): MAAZeroDetPort = {
    val mAAZeroDetPort = new MAAZeroDetPort(widthOf(mAAJoinPort.andData), widthOf(andCount),
      widthOf(mAAJoinPort.maskData), widthOf(mAAJoinPort.maskCount))
    mAAZeroDetPort.cycPrd := mAAJoinPort.cycPrd
    mAAZeroDetPort.cycCnt := mAAJoinPort.cycCnt
    mAAZeroDetPort.maskData := mAAJoinPort.maskData
    mAAZeroDetPort.maskCount := mAAJoinPort.maskCount
    mAAZeroDetPort.andData := mAAJoinPort.andData
    mAAZeroDetPort.notZero := notZero
    mAAZeroDetPort.andCount := andCount
    mAAZeroDetPort
  }

  def changeAndCount(mAAZeroDetPort: MAAZeroDetPort, andCount: UInt): MAAZeroDetPort = {
    val newMAAZeroDetPort = new MAAZeroDetPort(widthOf(mAAZeroDetPort.andData), widthOf(andCount),
      widthOf(mAAZeroDetPort.maskData), widthOf(mAAZeroDetPort.maskCount))
    newMAAZeroDetPort.cycPrd := mAAZeroDetPort.cycPrd
    newMAAZeroDetPort.cycCnt := mAAZeroDetPort.cycCnt
    newMAAZeroDetPort.maskData := mAAZeroDetPort.maskData
    newMAAZeroDetPort.maskCount := mAAZeroDetPort.maskCount
    newMAAZeroDetPort.andData := mAAZeroDetPort.andData
    newMAAZeroDetPort.notZero := mAAZeroDetPort.notZero
    newMAAZeroDetPort.andCount := andCount
    newMAAZeroDetPort
  }
}

case class MAAFilterPort(andDataWidth: Int, andCountWidth: Int, maskDataWidth: Int,
                         maskCountWidth: Int, baseAddrWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val andData = Bits(andDataWidth bits)
  val andCount = UInt(andCountWidth bits)
  val maskData = Bits(maskDataWidth bits)
  val maskCount = UInt(maskCountWidth bits)
  val baseAddr = UInt(baseAddrWidth bits)
}

object MAAFilterPort{
  def apply(mAAZeroDetPort: MAAZeroDetPort, baseAddr: UInt): MAAFilterPort = {
    val mAAFilterPort = new MAAFilterPort(widthOf(mAAZeroDetPort.andData), widthOf(mAAZeroDetPort.andCount),
      widthOf(mAAZeroDetPort.maskData), widthOf(mAAZeroDetPort.maskCount), widthOf(baseAddr))
    mAAFilterPort.notZero := mAAZeroDetPort.notZero
    mAAFilterPort.stepIncr := mAAZeroDetPort.cycPrd.willEnable
    mAAFilterPort.andData := mAAZeroDetPort.andData
    mAAFilterPort.andCount := mAAZeroDetPort.andCount
    mAAFilterPort.maskData := mAAZeroDetPort.maskData
    mAAFilterPort.maskCount := mAAZeroDetPort.maskCount
    mAAFilterPort.baseAddr := baseAddr
    mAAFilterPort
  }
}

case class MAABubblePort(maskDataWidth: Int, ohDataWidth: Int, baseAddrWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val maskData = Bits(maskDataWidth bits)
  val ohData = Bits(ohDataWidth bits)
  val baseAddr = UInt(baseAddrWidth bits)
}

object MAABubblePort{
  def apply(mAAFilterPort: MAAFilterPort, ohData: Bits): MAABubblePort = {
    val mAABubblePort = new MAABubblePort(widthOf(mAAFilterPort.maskData),
      widthOf(ohData), widthOf(mAAFilterPort.baseAddr))
    mAABubblePort.ohData := ohData
    mAABubblePort.notZero := mAAFilterPort.notZero
    mAABubblePort.stepIncr := mAAFilterPort.stepIncr
    mAABubblePort.maskData := mAAFilterPort.maskData
    mAABubblePort.baseAddr := mAAFilterPort.baseAddr
    mAABubblePort
  }
}

case class MAAGenBitsPort(maskDataWidth: Int, bitsDataWidth: Int, baseAddrWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val maskData = Bits(maskDataWidth bits)
  val bitsData = Bits(bitsDataWidth bits)
  val baseAddr = UInt(baseAddrWidth bits)
}

object MAAGenBitsPort{
  def apply(mAABubblePort: MAABubblePort, bitsData: Bits): MAAGenBitsPort = {
    val mAAGenBitsPort = new MAAGenBitsPort(widthOf(mAABubblePort.maskData),
      widthOf(bitsData), widthOf(mAABubblePort.baseAddr))
    mAAGenBitsPort.bitsData := bitsData
    mAAGenBitsPort.notZero := mAABubblePort.notZero
    mAAGenBitsPort.stepIncr := mAABubblePort.stepIncr
    mAAGenBitsPort.maskData := mAABubblePort.maskData
    mAAGenBitsPort.baseAddr := mAABubblePort.baseAddr
    mAAGenBitsPort
  }
}

case class MAAGenMaskPort(maskDataWidth: Int, baseAddrWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val maskData = Bits(maskDataWidth bits)
  val baseAddr = UInt(baseAddrWidth bits)
}

object MAAGenMaskPort{
  def apply(mAAGenBitsPort: MAAGenBitsPort, maskData: Bits): MAAGenMaskPort = {
    val mAAGenMaskPort = new MAAGenMaskPort(widthOf(maskData), widthOf(mAAGenBitsPort.baseAddr))
    mAAGenMaskPort.notZero := mAAGenBitsPort.notZero
    mAAGenMaskPort.stepIncr := mAAGenBitsPort.stepIncr
    mAAGenMaskPort.baseAddr := mAAGenBitsPort.baseAddr
    mAAGenMaskPort.maskData := maskData
    mAAGenMaskPort
  }
}

case class MAAGenOffsetPort(baseAddrWidth: Int, offsetAddrWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val baseAddr = UInt(baseAddrWidth bits)
  val offsetAddr = UInt(offsetAddrWidth bits)
}

object MAAGenOffsetPort{
  def apply(mAAGenMaskPort: MAAGenMaskPort, offsetAddr: UInt): MAAGenOffsetPort = {
    val mAAGenOffsetPort = new MAAGenOffsetPort(widthOf(mAAGenMaskPort.baseAddr), widthOf(offsetAddr))
    mAAGenOffsetPort.notZero := mAAGenMaskPort.notZero
    mAAGenOffsetPort.stepIncr := mAAGenMaskPort.stepIncr
    mAAGenOffsetPort.baseAddr := mAAGenMaskPort.baseAddr
    mAAGenOffsetPort.offsetAddr := offsetAddr
    mAAGenOffsetPort
  }
}

case class MAAGenAddressPort(addressWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val address = UInt(addressWidth bits)
}

object MAAGenAddressPort{
  def apply(mAAGenOffsetPort: MAAGenOffsetPort, address: UInt): MAAGenAddressPort = {
    val mAAGenAddressPort = new MAAGenAddressPort(widthOf(address))
    mAAGenAddressPort.notZero := mAAGenOffsetPort.notZero
    mAAGenAddressPort.stepIncr := mAAGenOffsetPort.stepIncr
    mAAGenAddressPort.address := address
    mAAGenAddressPort
  }
}

case class MAAGetWeightDataPort(weightWidth: Int) extends Bundle {
  val notZero = Bool()
  val stepIncr = Bool()
  val notZeroAndStepIncr = Bool()
  val zeroAndStepIncr = Bool()
  val weightData = SInt(weightWidth bits)
}

object MAAGetWeightDataPort{
  def apply(notZero: Bool, stepIncr: Bool, weightData: SInt): MAAGetWeightDataPort = {
    val mAAGetWeightDataPort = new MAAGetWeightDataPort(widthOf(weightData))
    mAAGetWeightDataPort.notZero := notZero
    mAAGetWeightDataPort.stepIncr := stepIncr
    mAAGetWeightDataPort.notZeroAndStepIncr := notZero & stepIncr
    mAAGetWeightDataPort.zeroAndStepIncr := !notZero & stepIncr
    mAAGetWeightDataPort.weightData := weightData
    mAAGetWeightDataPort
  }
}

object MAAGetWeightData{
  def apply(maskWidth: Int,
            kernel: Kernel,
            initWeight: Seq[Seq[Int]],
            portList: Seq[Int]) = {
    new MAAGetWeightData(
      maskWidth,
      kernel,
      initWeight,
      portList
    )
  }

  def apply(input: Vec[Stream[Bits]],
            mask: Vec[Stream[MAAGetMaskDataPort]],
            kernel: Kernel,
            initWeight: Seq[Seq[Int]],
            portList: Seq[Int]) = {
    val mAAGetWeightData = new MAAGetWeightData(
      mask.head.maskData.getWidth,
      kernel,
      initWeight,
      portList
    )
    (input, mAAGetWeightData.io.input).zipped.foreach(_ >/-> _)
    (mask, mAAGetWeightData.io.mask).zipped.foreach(_ >/-> _)
    mAAGetWeightData.io.output
  }
}

/**
 * @param kernel The shape of kernel
 * @param initWeight The initial weight data for memory
 * @param portList The list of port for each weight memory
 *                 -> e.g portList = Seq(1, 2, 1), initMask = Seq(
 */
class MAAGetWeightData(val maskWidth: Int,
                       val kernel: Kernel,
                       val initWeight: Seq[Seq[Int]],
                       val portList: Seq[Int]) extends Component {

  assert(portList.sum == initWeight.length)
  val parallelCo = portList.sum
  val weightWidth = initWeight.map(_.map(howManyBits).max)

  val io = new Bundle {
    val mask = Vec(slave(Stream(MAAGetMaskDataPort(maskWidth))), parallelCo)
    val input = Vec(slave(Stream(Bits(maskWidth bits))), parallelCo)
    val output = Vec(weightWidth.map(x => master(Stream(MAAGetWeightDataPort(x)))))
  }

  def mod(n: Int, m: Int): Int = (n % m + m) % m

  val (mergeWeight, weightRanges, weightIndex) = mergeDataByPort(initWeight, portList)
  val weightMem = mergeWeight.map{ weight =>
    val width = weight.map(howManyBits).max
    Mem(SInt(width bits), weight.map(S(_, width bits)))
  }

  // Combine mask and input, and calculate the andData and maskCount
  val joins = (io.input, io.mask).zipped.map((input, mask) => (StreamJoin(mask, input) ~
    MAAJoinPort(mask.payload, CountOne(mask.maskData), mask.maskData & input.payload)).s2mPipe().m2sPipe())

  // Zero detection and calculate the andCount
  val zeroDets = joins.map(join => (join ~ MAAZeroDetPort(
    join.payload, join.andData =/= 0, CountOne(join.andData))).m2sPipe())

  // Accumulated none zero count of mask
  // base -> indicate the address when timeStep Inc
  // offset -> indicate the address in real time
  val initMAddrs = weightRanges.map(x => mod(x.start - 1, 1 << log2Up(x.high + 1)))
  val mbAddrs = (initMAddrs, weightRanges).zipped.map((initMAddr, weightRange) =>
    RegInit(U(initMAddr, log2Up(weightRange.high + 1) bits)))
  val moAddrs = (initMAddrs, weightRanges).zipped.map((initMAddr, weightRange) =>
    RegInit(U(initMAddr, log2Up(weightRange.high + 1) bits)))
  // Idea from StreamFifo, just like the emptyTracker, the msb indicate whether there is still a spike
  val andCounts = zeroDets.map(zeroDet => U((1 << widthOf(zeroDet.andCount)) + 1,
    widthOf(zeroDet.andCount) + 1 bits) - zeroDet.andCount)
  // Filter the zero data
  val filters = (zeroDets, moAddrs, andCounts).zipped.map((zeroDet, moAddr, andCount) =>
    Stream(MAAFilterPort(MAAZeroDetPort.changeAndCount(zeroDet.payload, andCount), moAddr)))
  val filterPipes = filters.map(_.s2mPipe())
  (0 until parallelCo).foreach { pCo =>
    filters(pCo).payload := MAAFilterPort(MAAZeroDetPort.
      changeAndCount(zeroDets(pCo).payload, andCounts(pCo)), moAddrs(pCo))
    val notZeroOrTsInc = filters(pCo).notZero | filters(pCo).stepIncr
    filters(pCo).valid := zeroDets(pCo).valid & notZeroOrTsInc
    zeroDets(pCo).ready := filters(pCo).ready | !notZeroOrTsInc
    when(zeroDets(pCo).fire) {
      moAddrs(pCo) := (moAddrs(pCo) + zeroDets(pCo).maskCount).resized
      when(zeroDets(pCo).cycPrd.willNotOverflow) {
        moAddrs(pCo) := mbAddrs(pCo)
      }
      when(zeroDets(pCo).cycPrd.willOverflow) {
        mbAddrs(pCo) := (moAddrs(pCo) + zeroDets(pCo).maskCount).resized
      }
      when(zeroDets(pCo).cycCnt.willOverflow) {
        moAddrs(pCo) := initMAddrs(pCo)
        mbAddrs(pCo) := initMAddrs(pCo)
      }
    }
  }

  // Bubble the ohData
  val bubbleRValids = filterPipes.map(x => RegNextWhen(x.valid, x.ready, False))
  val bubbleRDatas = filterPipes.map(x => Reg(cloneOf(x.payload)))
  val ohDatas = bubbleRDatas.map(x => OHMasking.firstV2(x.andData))
  //   filterPipe ~ MAABubblePort(filterPipe.payload, ohData))
  val bubbles = (filterPipes, ohDatas).zipped.map((x, y) => Stream(MAABubblePort(x.payload, y)))
  val bubblePipes = bubbles.map(_.s2mPipe().m2sPipe())

  (0 until parallelCo).foreach { pCo =>
    when(filterPipes(pCo).ready) {
      bubbleRDatas(pCo) := filterPipes(pCo).payload
    } elsewhen (bubbles(pCo).fire) {
      bubbleRDatas(pCo).andData := bubbleRDatas(pCo).andData & ~ohDatas(pCo)
      bubbleRDatas(pCo).andCount := bubbleRDatas(pCo).andCount + 1
    }
    // Only when it is the last data will the tsInc and lastTsInc be valid.
    bubbles(pCo).notZero := bubbleRDatas(pCo).notZero
    bubbles(pCo).stepIncr := bubbleRDatas(pCo).stepIncr & bubbleRDatas(pCo).andCount.msb
    bubbles(pCo).baseAddr := bubbleRDatas(pCo).baseAddr
    bubbles(pCo).maskData := bubbleRDatas(pCo).maskData
    bubbles(pCo).ohData := ohDatas(pCo)
    bubbles(pCo).valid := bubbleRValids(pCo)
    filterPipes(pCo).ready := (bubbles(pCo).ready & bubbleRDatas(pCo).andCount.msb) | !bubbles(pCo).valid
  }

  // Generate the bitsData -> e.g maskData = 01110, andData = 01100, ohData = 00100 -> bitsData = 00111
  val bitsDatas = bubblePipes.map(x => SetFromFirstOne(x.ohData.reversed).reversed)
  //   bubblePipe ~ MAAGenBitsPort(bubblePipe.payload, bitsData))
  val genBits = (bubblePipes, bitsDatas).zipped.map((x, y) => Stream(MAAGenBitsPort(x.payload, y)))
  (genBits, bubblePipes, bitsDatas).zipped.foreach{ (x, y, z) =>
    x.payload := MAAGenBitsPort(y.payload, z)
    x.arbitrationFrom(y)
  }
  val genBitsPipes = genBits.map(_.m2sPipe())

  // Generate the maskData -> e.g maskData = 01110, bitsData = 00111 -> maskData = 00110
  val maskDatas = genBitsPipes.map(x => x.maskData & x.bitsData)
  //   genBitsPipe ~ MAAGenMaskPort(genBitsPipe.payload, maskData))
  val genMasks = (genBitsPipes, maskDatas).zipped.map((x, y) => Stream(MAAGenMaskPort(x.payload, y)))
  (genMasks, genBitsPipes, maskDatas).zipped.foreach{ (x, y, z) =>
    x.payload := MAAGenMaskPort(y.payload, z)
    x.arbitrationFrom(y)
  }
  val genMaskPipes = genMasks.map(_.m2sPipe())

  // Generate the offsetAddr -> e.g maskData = 01110 -> offsetAddr = 2
  val offsetAddrs = genMaskPipes.map(x => CountOne(x.maskData))
  //   genMaskPipe ~ MAAGenOffsetPort(genMaskPipe.payload, offsetAddr))
  val genOffsets = (genMaskPipes, offsetAddrs).zipped.map((x, y) => Stream(MAAGenOffsetPort(x.payload, y)))
  (genOffsets, genMaskPipes, offsetAddrs).zipped.foreach{ (x, y, z) =>
    x.payload := MAAGenOffsetPort(y.payload, z)
    x.arbitrationFrom(y)
  }
  val genOffsetPipes = genOffsets.map(_.m2sPipe())

  // Generate the address of weight (base + offset)
  val genAddress = (genOffsetPipes, moAddrs).zipped.map((x, y) => Stream(MAAGenAddressPort(x.payload, y)))
  (genAddress, genOffsetPipes).zipped.foreach { (x, y) =>
    x.payload := MAAGenAddressPort(y.payload, (y.baseAddr + y.offsetAddr).resize(x.addressWidth))
    x.arbitrationFrom(y)
  }
  val genAddressPipes = genAddress.map(_.m2sPipe())

  // WeightMem Read Command
  val weights = genAddressPipes.zipWithIndex.map { case (rCmd, index) => MemM2sPipe(AnyMemReadSync(
    weightMem(weightIndex(index)), TupleBundle(rCmd.notZero, rCmd.stepIncr), rCmd ~ rCmd.address)) }

  (weights, io.output).zipped.foreach((weight, output) =>
    weight ~ MAAGetWeightDataPort(weight.linked._1, weight.linked._2, weight.value.resize(output.payload.weightData.getWidth)) >> output)
}