import spinal.core._
import spinal.lib._
import SparseNNUtils._

import scala.math._
import scala.language.postfixOps

object Neuron {
  def apply(node: BasicNodeTrait): Neuron = new Neuron(node)
  def apply(input: Stream[SInt], node: BasicNodeTrait): Stream[Bits] = {
    val neuron = Neuron(node)
    input >> neuron.io.input
    neuron.io.output
  }
}

/**
 * Fully redesigned allowing improved timing closure.
 * @param node The parameter of neuron node
 */
class Neuron(val node: BasicNodeTrait) extends Component {

  val noFire = node.isInstanceOf[NoFireNode]
  val outputWidth = if (noFire) node.vMemWidth else 1

  val io = new Bundle {
    val input = slave(Stream(SInt(node.vMemWidth bits)))
    val output = master(Stream(Bits(outputWidth bits)))
  }

  val input = node match {
    case _: NoFireNode | _: IFNode | _: VectorIFNode =>
      io.input
    case lifNode: LIFNode =>
      (io.input ~ (io.input.payload / lifNode.tau)).m2sPipe()
    case vLifNode: VectorLIFNode =>
      (io.input ~ (io.input.payload / vLifNode.tau)).m2sPipe()
    case _ =>
      throw new Exception("Unsupported node type")
  }

  val vMem = RegInit(S(0, node.vMemWidth bits))
  val vMemDecay = node match {
    case _: NoFireNode | _: IFNode | _: VectorIFNode =>
      vMem
    case lifNode: LIFNode =>
      RegNext(vMem / (lifNode.tau / (lifNode.tau - 1)))
    case vLifNode: VectorLIFNode =>
      RegNext(vMem / (vLifNode.tau / (vLifNode.tau - 1)))
    case _ =>
      throw new Exception("Unsupported node type")
  }
  val vMemNext = node match {
    case _: NoFireNode =>
      input.payload + vMemDecay
    case _: IFNode | _: VectorIFNode =>
      RegNextWhen(input.payload + vMemDecay, input.fire)
    case _: LIFNode | _: VectorLIFNode =>
      RegNext(RegNext(input.payload) + vMemDecay)
    case _ =>
      throw new Exception("Unsupported node type")
  }

  node match {
    case noFireNode: NoFireNode =>
      val tsCnt = UpCounter(noFireNode.step, input.fire)
      when (input.fire) {
        vMem := vMemNext
        when (tsCnt.willOverflowIfEna) {
          vMem := 0
        }
      }
      input.ready := io.output.ready | tsCnt.willNotOverflowIfEna
      io.output.payload := vMemNext.asBits
      io.output.valid := input.valid & tsCnt.willOverflowIfEna

    case ifNode: IFNode =>
      // CLK0 -> input, vMem
      // CLK1 -> vMemNext, dly1InputFire
      // CLK2 -> vMemExceed, tsCnt
      val tsCnt = UpCounter(ifNode.step, io.output.fire)
      val dly1InputFire = RegNext(input.fire, False)
      val vMemExceed = RegNextWhen(vMemNext > ifNode.threshold, dly1InputFire, False)
      val dly1VMemNext = RegNextWhen(vMemNext, dly1InputFire)
      when (io.output.fire) {
        vMem := dly1VMemNext
        when (tsCnt.willOverflowIfEna | vMemExceed) {
          vMem := ifNode.reset
        }
      }
      val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
      val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly1InputFire)
      io.output.payload := vMemExceed.asBits
      io.output.valid := rValid
      input.ready := rReady

    case lifNode: LIFNode =>
      // CLK0 -> input, vMem
      // CLK1 -> vMemDecay, dlyInput, dly1InputFire
      // CLK2 -> vMemNext, dly2InputFire
      // CLK3 -> vMemExceed, tsCnt
      val tsCnt = UpCounter(lifNode.step, io.output.fire)
      val dly2InputFire = Delay(input.fire, 2, init = False)
      val vMemExceed = RegNextWhen(vMemNext > lifNode.threshold, dly2InputFire, False)
      val dly1VMemNext = RegNextWhen(vMemNext, dly2InputFire)
      when (io.output.fire) {
        vMem := dly1VMemNext
        when (tsCnt.willOverflowIfEna | vMemExceed) {
          vMem := lifNode.reset
        }
      }
      val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
      val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly2InputFire)
      io.output.payload := vMemExceed.asBits
      io.output.valid := rValid
      input.ready := rReady

    case vectorIFNode: VectorIFNode =>
      val uniform = vectorIFNode.threshold.forall(_ == vectorIFNode.threshold.head)
      if (uniform) {
        // Just like the single IFNode
        val tsCnt = UpCounter(vectorIFNode.step, io.output.fire)
        val dly1InputFire = RegNext(input.fire, False)
        val vMemExceed = RegNextWhen(vMemNext > vectorIFNode.threshold.head, dly1InputFire, False)
        val dly1VMemNext = RegNextWhen(vMemNext, dly1InputFire)
        when (io.output.fire) {
          vMem := dly1VMemNext
          when (tsCnt.willOverflowIfEna | vMemExceed) {
            vMem := vectorIFNode.reset
          }
        }
        val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
        val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly1InputFire)
        io.output.payload := vMemExceed.asBits
        io.output.valid := rValid
        input.ready := rReady
      } else {
        val thresWidth = vectorIFNode.threshold.map(howManyBits).max
        val thresholdMem = Mem(SInt(thresWidth bits), vectorIFNode.threshold.map(S(_, thresWidth bits)))
        val thresholdRCmd = CycleTransferCmd(vectorIFNode.threshold.indices, vectorIFNode.step)
        val threshold = MemM2sPipe(AnyMemReadSync(
          thresholdMem, thresholdRCmd.cycPrd.willOverflowIfEna, thresholdRCmd ~ thresholdRCmd.address))

        // CLK0 -> input, vMem
        // CLK1 -> vMemNext, dly1InputFire
        val dly1InputFire = RegNext(input.fire, False)
        val vMemExceed = RegNextWhen(vMemNext > threshold.value, dly1InputFire, False)
        val dly1VMemNext = RegNextWhen(vMemNext, dly1InputFire)
        when (io.output.fire) {
          vMem := dly1VMemNext
          when (threshold.linked | vMemExceed) {
            vMem := vectorIFNode.reset
          }
        }
        val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
        val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly1InputFire)
        io.output.payload := vMemExceed.asBits
        io.output.valid := rValid
        input.ready := rReady
        threshold.ready := io.output.fire
      }

    case vectorLIFNode: VectorLIFNode =>
      val uniform = vectorLIFNode.threshold.forall(_ == vectorLIFNode.threshold.head)
      if (uniform) {
        // Just like the single LIFNode
        val tsCnt = UpCounter(vectorLIFNode.step, io.output.fire)
        val dly2InputFire = Delay(input.fire, 2, init = False)
        val vMemExceed = RegNextWhen(vMemNext > vectorLIFNode.threshold.head, dly2InputFire, False)
        val dly1VMemNext = RegNextWhen(vMemNext, dly2InputFire)
        when (io.output.fire) {
          vMem := dly1VMemNext
          when (tsCnt.willOverflowIfEna | vMemExceed) {
            vMem := vectorLIFNode.reset
          }
        }
        val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
        val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly2InputFire)
        io.output.payload := vMemExceed.asBits
        io.output.valid := rValid
        input.ready := rReady
      } else {
        val thresWidth = vectorLIFNode.threshold.map(howManyBits).max
        val thresholdMem = Mem(SInt(thresWidth bits), vectorLIFNode.threshold.map(S(_, thresWidth bits)))
        val thresholdRCmd = CycleTransferCmd(vectorLIFNode.threshold.indices, vectorLIFNode.step)
        val threshold = MemM2sPipe(AnyMemReadSync(
          thresholdMem, thresholdRCmd.cycPrd.willOverflowIfEna, thresholdRCmd ~ thresholdRCmd.address))

        // CLK0 -> input, vMem
        // CLK1 -> vMemDecay, dlyInput, dly1TsInc, dly1TswillOverflowIfEna, dly1Threshold
        // CLK2 -> vMemNext, dly2TsInc, dly2TswillOverflowIfEna, dly2Threshold
        val dly2InputFire = Delay(input.fire, 2, init = False)
        val vMemExceed = RegNextWhen(vMemNext > threshold.value, dly2InputFire, False)
        val dly1VMemNext = RegNextWhen(vMemNext, dly2InputFire)
        when (io.output.fire) {
          vMem := dly1VMemNext
          when (threshold.linked | vMemExceed) {
            vMem := vectorLIFNode.reset
          }
        }
        val rReady = RegInit(True) clearWhen (input.fire) setWhen (io.output.fire)
        val rValid = RegInit(False) clearWhen (io.output.ready) setWhen (dly2InputFire)
        io.output.payload := vMemExceed.asBits
        io.output.valid := rValid
        input.ready := rReady
        threshold.ready := io.output.fire
      }
  }
}