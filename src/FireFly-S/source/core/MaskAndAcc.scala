import spinal.core._
import spinal.lib._
import SparseNNUtils._
import spinal.core.internals.BaseNode

import scala.annotation.tailrec
import scala.math._
import scala.language.postfixOps

case class MAAWDataPort(wOrDataWidth: Int) extends Bundle {
  val wOrbData = SInt(wOrDataWidth bits)
  val isBias = Bool()
}

object MAAWDataPort{
  def apply(wOrbData: SInt, isBias: Bool): MAAWDataPort = {
    val mAAWDataPort = MAAWDataPort(widthOf(wOrbData))
    mAAWDataPort.wOrbData := wOrbData
    mAAWDataPort.isBias := isBias
    mAAWDataPort
  }
}

object MaskAndAcc{
  def apply(node: BasicNodeTrait, kernel: Kernel,
            initMask: Seq[Seq[BigInt]], maskPortList: Seq[Int],
            initBias: Seq[Seq[Int]], biasPortList: Seq[Int],
            initWeight: Seq[Seq[Int]], weightPortList: Seq[Int]): MaskAndAcc = {
    new MaskAndAcc(node, kernel, initMask, maskPortList,
      initBias, biasPortList, initWeight, weightPortList)
  }

  def apply(input: Stream[Bits], node: BasicNodeTrait, kernel: Kernel,
            initMask: Seq[Seq[BigInt]], maskPortList: Seq[Int],
            initBias: Seq[Seq[Int]], biasPortList: Seq[Int],
            initWeight: Seq[Seq[Int]], weightPortList: Seq[Int], fifoDepth: Int = 0): Vec[Stream[Bits]] = {
    val maskAndAcc = MaskAndAcc(node, kernel, initMask,
      maskPortList, initBias, biasPortList, initWeight, weightPortList)
    val parallelCo = maskPortList.sum
    val inputFork = StreamFork(input, parallelCo)
    val inputFifo = Seq.fill(parallelCo)(StreamFifo(input.payload, fifoDepth))
    (inputFork, inputFifo).zipped.foreach(_ >/-> _.io.push)
    (inputFifo, maskAndAcc.io.input).zipped.foreach(_.io.pop >> _)
    maskAndAcc.io.output
  }
}

/**
 * Fully redesigned allowing improved timing closure.
 * @param node The type of neuron node
 * @param kernel The shape of kernel
 * @param initMask The initial value of mask
 * @param maskPortList The list of mask port
 * @param initBias The initial value of bias
 * @param biasPortList The list of bias port
 * @param initWeight The initial value of weight
 * @param weightPortList The list of weight port
 */
class MaskAndAcc(val node: BasicNodeTrait,
                 val kernel: Kernel,
                 val initMask: Seq[Seq[BigInt]],
                 val maskPortList: Seq[Int],
                 val initBias: Seq[Seq[Int]],
                 val biasPortList: Seq[Int],
                 val initWeight: Seq[Seq[Int]],
                 val weightPortList: Seq[Int]) extends Component {

  require(node.isInstanceOf[NodeTrait[Seq[Seq[Int]]]] ||
    node.isInstanceOf[NoFireNode], "The node must be a MatrixNode or NoFireNode")
  assert(maskPortList.sum == initMask.length && biasPortList.sum == initBias.length &&
    weightPortList.sum == initWeight.length && maskPortList.sum == biasPortList.sum &&
    biasPortList.sum == weightPortList.sum, "The length or port num of mask, bias and weight must be equal")

  val parallelCo = maskPortList.sum
  val parallelCi = initMask.flatten.map(howManyBits).max
  val noFire = node.isInstanceOf[NoFireNode]
  val outputWidth = if (noFire) node.vMemWidth else 1

  val io = new Bundle {
    val input = Vec(slave(Stream(Bits(parallelCi bits))), parallelCo)
    val output = Vec(master(Stream(Bits(outputWidth bits))), parallelCo)
  }

  def mod(n: Int, m: Int): Int = (n % m + m) % m

  val mask = MAAGetMaskData(kernel, node.step, initMask, maskPortList)
  val weight = MAAGetWeightData(io.input, mask, kernel, initWeight, weightPortList)
  val (mergeBias, biasRanges, biasIndex) = mergeDataByPort(initBias, biasPortList)

  val biasMem = mergeBias.map{ bias =>
    val width = bias.map(howManyBits).max
    Mem(SInt(width bits), bias.map(S(_, width bits)))
  }
  val biasRCmd = biasRanges.map(x => CycleTransferCmd(x, node.step))
  val bias = biasRCmd.zipWithIndex.map { case (rCmd, pCo) =>
    MemM2sPipe(AnyMemReadSync(biasMem(biasIndex(pCo)), rCmd ~ rCmd.address))}

  // Combine weight and bias
  val biasWidth = initBias.map(_.map(howManyBits).max)
  val weightWidth = initWeight.map(_.map(howManyBits).max)
  val wOrbWidth = (weightWidth, biasWidth).zipped.map((x, y) => max(x, y))
  val wData = wOrbWidth.map(x => Stream(MAAWDataPort(x)))
  val wDataPipe = wData.map(_.s2mPipe().m2sPipe())
  val needOneClk4Bias = (weight, wData).zipped.map((x, y) =>
    RegInit(False) clearWhen (y.fire) setWhen (x.fire & x.notZeroAndStepIncr))
  (0 until parallelCo).foreach{ pCo =>
    wData(pCo).wOrbData := Mux(weight(pCo).notZero & !needOneClk4Bias(pCo),
      weight(pCo).weightData.resize(wOrbWidth(pCo) bits), bias(pCo).payload.resize(wOrbWidth(pCo) bits))
    wData(pCo).isBias := weight(pCo).zeroAndStepIncr | needOneClk4Bias(pCo)
    wData(pCo).valid := weight(pCo).valid | needOneClk4Bias(pCo)
    weight(pCo).ready := !needOneClk4Bias(pCo) & wData(pCo).ready
    bias(pCo).ready := (weight(pCo).valid & weight(pCo).zeroAndStepIncr | needOneClk4Bias(pCo)) & wData(pCo).ready
  }

  // Accumulate the weight data (and bias)
  val wSum = Vec.fill(parallelCo)(RegInit(S(0, node.vMemWidth bits)))
  val wSumNext = (wSum, wDataPipe).zipped.map((x, y) => x + y.wOrbData)
  val genWSum = Vec.fill(parallelCo)(Stream(SInt(node.vMemWidth bits)))
  val genWSumPipe = genWSum.map(_.s2mPipe().m2sPipe())
  (0 until parallelCo).foreach{ pCo =>
    genWSum(pCo).payload := wSumNext(pCo)
    genWSum(pCo).valid := wDataPipe(pCo).valid & wDataPipe(pCo).isBias
    wDataPipe(pCo).ready := !wDataPipe(pCo).isBias | genWSum(pCo).ready
    when(wDataPipe(pCo).fire) {
      wSum(pCo) := Mux(wDataPipe(pCo).isBias, S(0), wSumNext(pCo))
    }
  }

  val neurons = (0 until parallelCo).map { pCo =>
    node match {
      case _: NoFireNode =>
        Neuron(node)
      case matrixIFNode: MatrixIFNode =>
        val vectorIFNode = VectorIFNode(
          matrixIFNode.vMemWidth,
          matrixIFNode.threshold(pCo),
          matrixIFNode.step,
          matrixIFNode.reset
        )
        Neuron(vectorIFNode)
      case matrixLIFNode: MatrixLIFNode =>
        val vectorLIFNode = VectorLIFNode(
          matrixLIFNode.vMemWidth,
          matrixLIFNode.threshold(pCo),
          matrixLIFNode.step,
          matrixLIFNode.tau,
          matrixLIFNode.reset
        )
        Neuron(vectorLIFNode)
      case _ =>
        throw new Exception("Unsupported node type")
    }
  }

  (genWSumPipe, neurons, io.output).zipped.foreach { (input, neuron, output) =>
    input >> neuron.io.input
    neuron.io.output >> output
  }

}