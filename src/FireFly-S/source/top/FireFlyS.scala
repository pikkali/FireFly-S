import spinal.core._
import spinal.lib._
import SparseNNUtils._

import scala.language.postfixOps

/**
 * FireFly-S top-level reconfigurable spatial SNN accelerator with inter-layer pipelining
 * and dual-side (weight + activation) fine-grained sparsity exploitation.
 */
case class FireFlyS(
    layer: Seq[LayerInfo],
    fifoDepth: Seq[Int],
    initMask: Seq[Seq[Seq[BigInt]]],
    maskPortList: Seq[Seq[Int]],
    initBias: Seq[Seq[Seq[Int]]],
    biasPortList: Seq[Seq[Int]],
    initWeight: Seq[Seq[Seq[Int]]],
    weightPortList: Seq[Seq[Int]]
) extends Component {

  assert(
    (maskPortList, biasPortList, weightPortList).zipped.forall((m, b, w) => m.sum == b.sum && m.sum == w.sum),
    "Total port counts for mask, bias, and weight must match for every layer."
  )

  val parallelCo = weightPortList.map(_.sum)
  val padChannelOut = (layer, parallelCo).zipped.map((l, pCo) =>
    (pCo - l.kernel.channelOut % pCo) % pCo + l.kernel.channelOut
  )
  val tileCo = (padChannelOut, parallelCo).zipped.map(_ / _)
  val tileCi = Seq(1) ++ tileCo.init
  val parallelCi = Seq(layer.head.kernel.channelIn) ++ parallelCo.init

  val io = new Bundle {
    val input  = slave(Stream(Bits(parallelCi.head bits)))
    val output = master(Stream(Vec(SInt(layer.last.node.vMemWidth bits), parallelCo.last)))
  }

  noIoPrefix()

  val fMap = io.input +: parallelCo.init.map(pCo => Stream(Bits(pCo bits))) :+
    Stream(Bits(layer.last.node.vMemWidth * parallelCo.last bits))
  val step = layer.head.node.step
  assert(layer.forall(_.node.step == step), "All layers must share the same number of time steps.")

  val anyPadding = layer.indices.map { l =>
    val tile = step * tileCi(l)
    val inFMap = FMap(layer(l).inputFMap.width * tile, layer(l).inputFMap.height)
    val padding = Padding(
      layer(l).padding.left * tile, layer(l).padding.right * tile,
      layer(l).padding.up, layer(l).padding.down, layer(l).padding.elem
    )
    AnyPadding(fMap(l), inFMap, padding).s2mPipe().m2sPipe()
  }

  val lineBuffer = layer.indices.map(l =>
    LineBuffer(
      anyPadding(l), layer(l).paddedFMap, layer(l).kernel,
      step = step, tile = tileCi(l), repeat = tileCo(l)
    ).s2mPipe().m2sPipe()
  )

  val maskAndAcc = layer.indices.map { l =>
    val vectorOrNoFireNode: BasicNodeTrait = layer(l).node match {
      case ifNode: IFNode =>
        val threshold = Seq.fill(padChannelOut(l))(ifNode.threshold)
        VectorIFNode(ifNode.vMemWidth, threshold, ifNode.step, ifNode.reset)
      case vIFNode: VectorIFNode =>
        require(padChannelOut(l) == vIFNode.threshold.length || vIFNode.threshold.max > 0)
        val padThreshold = Seq.fill(padChannelOut(l) - vIFNode.threshold.length)(vIFNode.threshold.max)
        VectorIFNode(vIFNode.vMemWidth, vIFNode.threshold ++ padThreshold, vIFNode.step, vIFNode.reset)
      case lifNode: LIFNode =>
        val threshold = Seq.fill(padChannelOut(l))(lifNode.threshold)
        VectorLIFNode(lifNode.vMemWidth, threshold, lifNode.step, lifNode.tau, lifNode.reset)
      case vLIFNode: VectorLIFNode =>
        require(padChannelOut(l) == vLIFNode.threshold.length || vLIFNode.threshold.max > 0)
        val padThreshold = Seq.fill(padChannelOut(l) - vLIFNode.threshold.length)(vLIFNode.threshold.max)
        VectorLIFNode(
          vLIFNode.vMemWidth, vLIFNode.threshold ++ padThreshold, vLIFNode.step, vLIFNode.tau, vLIFNode.reset
        )
      case noFireNode: NoFireNode =>
        noFireNode
      case _ =>
        throw new IllegalArgumentException("Unsupported neuron node type")
    }

    val matrixOrNoFireNode: BasicNodeTrait = vectorOrNoFireNode match {
      case vectorIFNode: VectorIFNode =>
        val threshold = (0 until parallelCo(l)).map(i =>
          vectorIFNode.threshold.zipWithIndex.collect { case (elem, idx) if idx % parallelCo(l) == i => elem }
        )
        MatrixIFNode(vectorIFNode.vMemWidth, threshold, vectorIFNode.step, vectorIFNode.reset)
      case vectorLIFNode: VectorLIFNode =>
        val threshold = (0 until parallelCo(l)).map(i =>
          vectorLIFNode.threshold.zipWithIndex.collect { case (elem, idx) if idx % parallelCo(l) == i => elem }
        )
        MatrixLIFNode(vectorLIFNode.vMemWidth, threshold, vectorLIFNode.step, vectorLIFNode.tau, vectorLIFNode.reset)
      case noFireNode: NoFireNode =>
        noFireNode
      case _ =>
        throw new IllegalArgumentException("Unsupported neuron node type")
    }

    MaskAndAcc(
      lineBuffer(l), matrixOrNoFireNode, layer(l).kernel,
      initMask(l), maskPortList(l),
      initBias(l), biasPortList(l),
      initWeight(l), weightPortList(l),
      fifoDepth(l)
    )
  }

  val join = maskAndAcc.map(StreamJoin.vec(_)).map(x => (x ~ x.payload.asBits).halfPipe())
  val pool = layer.indices.map(l => MaxPooling(join(l), layer(l).activationFMap, layer(l).pooling, step * tileCo(l)))

  (pool, fMap.tail).zipped.foreach(_ >> _)
  fMap.last ~ Vec(fMap.last.payload.subdivideIn(parallelCo.last slices).map(_.asSInt)) >> io.output
}
