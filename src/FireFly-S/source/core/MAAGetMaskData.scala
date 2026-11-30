import spinal.core._
import spinal.lib._
import SparseNNUtils._

import scala.annotation.tailrec
import scala.math._
import scala.language.postfixOps

case class MAAGetMaskDataPort(maskWidth: Int) extends Bundle {
  val maskData = Bits(maskWidth bits)
  val cycLen = CounterFlag()
  val cycPrd = CounterFlag()
  val cycCnt = CounterFlag()
}

object MAAGetMaskDataPort{
  def apply(maskData: Bits, cycLen: CounterFlag,
            cycPrd: CounterFlag, cycCnt: CounterFlag): MAAGetMaskDataPort = {
    val mAAGetMaskDataPort = new MAAGetMaskDataPort(widthOf(maskData))
    mAAGetMaskDataPort.maskData := maskData
    mAAGetMaskDataPort.cycLen := cycLen
    mAAGetMaskDataPort.cycPrd := cycPrd
    mAAGetMaskDataPort.cycCnt := cycCnt
    mAAGetMaskDataPort
  }
}

object MAAGetMaskData{
  def apply[T <: Bits](kernel: Kernel,
                       cyclePeriod: Int,
                       initMask: Seq[Seq[BigInt]],
                       portList: Seq[Int]) = {
    new MAAGetMaskData(
      kernel,
      cyclePeriod,
      initMask,
      portList
    ).io.output
  }
}

/**
 * @param kernel The shape of kernel
 * @param cyclePeriod The period for each cycle
 * @param initMask The initial mask data for memory
 * @param portList The list of port for each mask memory
 *                 -> e.g portList = Seq(1, 2, 1), initMask = Seq(Seq(1, 2), Seq(3, 4), Seq(5, 6), Seq(7, 8))
 *                 -> initCombinedMask = Seq(Seq(1, 2), Seq(3, 4, 5, 6), Seq(7, 8))
 */
class MAAGetMaskData(val kernel: Kernel,
                     val cyclePeriod: Int,
                     val initMask: Seq[Seq[BigInt]],
                     val portList: Seq[Int]) extends Component {

  assert(portList.sum == initMask.length)
  val parallelCo = portList.sum
  val parallelCi = initMask.flatten.map(howManyBits).max
  val tileCi = ceil(kernel.channelIn / parallelCi.toDouble).toInt

  val io = new Bundle {
    val output = Vec(master(Stream(MAAGetMaskDataPort(parallelCi))), parallelCo)
  }

  val (mergeMask, maskRanges, maskIndex) = mergeDataByPort(initMask, portList)
  val maskMem = mergeMask.map(x => Mem(SInt(parallelCi bits), x.map(S(_, parallelCi bits))))
  val maskRCmd = maskRanges.map(x => CycleTransferCmd(
    Range(x.start, x.end, tileCi * kernel.area), cyclePeriod))
  val maskData = maskRCmd.zipWithIndex.map{ case (rCmd, pCo) => MemM2sPipe(AnyMemReadSync(
    maskMem(maskIndex(pCo)), TupleBundle(rCmd.cycLen, rCmd.cycPrd, rCmd.cycCnt), rCmd~rCmd.address))}

  (maskData, io.output).zipped.foreach{ case (mask, output) =>
    mask~MAAGetMaskDataPort(mask.value.asBits, mask.linked._1, mask.linked._2, mask.linked._3) >> output
  }
}