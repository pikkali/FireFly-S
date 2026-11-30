import spinal.core._
import spinal.lib._

import scala.math._
import scala.language.postfixOps

object MaxPooling{
  def apply[T <: Data](input: Stream[T],
                       inFMap: FMap,
                       pooling: Pooling,
                       tile: Int = 1) = {
    val maxPooling = new MaxPooling(input.payloadType, inFMap, pooling, tile)
    input >> maxPooling.io.push
    maxPooling.io.pop
  }
}

/**
 * Fully redesigned allowing improved timing closure.
 * @param dataType
 * @param inFMap The shape of input feature map
 * @param pooling The shape of pooling
 * @param tile The number of tile elements
 */
class MaxPooling[T <: Data](val dataType: HardType[T],
                            val inFMap: FMap,
                            val pooling: Pooling,
                            val tile: Int = 1) extends Component {
  require(inFMap.width >= pooling.width && inFMap.height >= pooling.height)
  require(inFMap.width % pooling.width == 0 && inFMap.height % pooling.height == 0)

  val io = new Bundle {
    val push = slave Stream (dataType)
    val pop = master Stream (dataType)
  }

  val outFMap = FMap(inFMap.width / pooling.width, inFMap.height / pooling.height)

  //----------------------------------- rowPooling -----------------------------------//
  val preRowPoolingPush = (pooling.width != 1) generate cloneOf(io.push)
  if (pooling.width != 1) {
    io.push >/-> preRowPoolingPush
  }

  val rCnt = (pooling.width != 1) generate UpCounter(tile, preRowPoolingPush.fire)
  val mxCnt = (pooling.width != 1) generate UpCounter(pooling.width, rCnt.willOverflow)

  val dly1MxOfIfInc = (pooling.width != 1) generate RegNextWhen(mxCnt.willOverflowIfEna, mxCnt.willEnable, True)
  val dly1MxNOfIfInc = (pooling.width != 1) generate RegNextWhen(mxCnt.willNotOverflowIfEna, mxCnt.willEnable, False)

  val rowPooling = (pooling.width != 1) generate StreamFifo(dataType, tile, forFMax = isPow2(tile))
  val colPooling = (pooling.height != 1) generate StreamFifo(dataType, tile * outFMap.width, forFMax = isPow2(tile * outFMap.width))

  val rowPoolingPush = (pooling.width != 1) generate cloneOf(rowPooling.io.push)
  val preRowPoolingPop = (pooling.width != 1) generate cloneOf(rowPooling.io.pop)
  if (pooling.width != 1) {
    rowPoolingPush.valid := preRowPoolingPush.valid & (preRowPoolingPop.valid | dly1MxOfIfInc) & mxCnt.willNotOverflowIfEna
    rowPoolingPush.payload := (preRowPoolingPush.payload.asBits | (preRowPoolingPop.payload.asBits &
      Vec.fill(preRowPoolingPop.payload.getBitsWidth)(dly1MxNOfIfInc).asBits)).asInstanceOf[T]

    rowPoolingPush >/-> rowPooling.io.push
    MemM2sPipe(rowPooling.io.pop) >/-> preRowPoolingPop
  }

  val rowPoolingPop = (pooling.width != 1) generate cloneOf(rowPooling.io.pop)
  if (pooling.width != 1) {
    rowPoolingPop.valid := preRowPoolingPush.valid & preRowPoolingPop.valid & mxCnt.willOverflowIfEna
    rowPoolingPop.payload := (preRowPoolingPush.payload.asBits | preRowPoolingPop.payload.asBits).asInstanceOf[T]
    preRowPoolingPush.ready := Mux(mxCnt.willOverflowIfEna, rowPoolingPop.fire,
      rowPoolingPush.ready & (rowPoolingPush.valid | dly1MxNOfIfInc))
    preRowPoolingPop.ready := Mux(mxCnt.willOverflowIfEna, rowPoolingPop.fire,
      rowPoolingPush.ready & rowPoolingPush.valid & dly1MxNOfIfInc)
  }

  //----------------------------------- colPooling -----------------------------------//
  val preColPoolingPush = (pooling.height != 1) generate cloneOf(colPooling.io.push)
  if (pooling.width != 1 && pooling.height != 1) {
    rowPoolingPop >/-> preColPoolingPush
  } else if (pooling.width == 1 && pooling.height != 1) {
    io.push >/-> preColPoolingPush
  } else if (pooling.width != 1 && pooling.height == 1) {
    rowPoolingPop >/-> io.pop
  } else {
    io.push >/-> io.pop
  }

  val cCnt = (pooling.height != 1) generate UpCounter(outFMap.width * tile, preColPoolingPush.fire)
  val myCnt = (pooling.height != 1) generate UpCounter(pooling.height, cCnt.willOverflow)

  val dly1MyOfIfInc = (pooling.height != 1) generate RegNextWhen(myCnt.willOverflowIfEna, myCnt.willEnable, True)
  val dly1MyNOfIfInc = (pooling.height != 1) generate RegNextWhen(myCnt.willNotOverflowIfEna, myCnt.willEnable, False)

  val colPoolingPush = (pooling.height != 1) generate cloneOf(colPooling.io.push)
  val preColPoolingPop = (pooling.height != 1) generate cloneOf(colPooling.io.pop)
  if (pooling.height != 1) {
    colPoolingPush.valid := preColPoolingPush.valid & (preColPoolingPop.valid | dly1MyOfIfInc) & myCnt.willNotOverflowIfEna
    colPoolingPush.payload := (preColPoolingPush.payload.asBits | (preColPoolingPop.payload.asBits &
      Vec.fill(preColPoolingPop.payload.getBitsWidth)(dly1MyNOfIfInc).asBits)).asInstanceOf[T]

    colPoolingPush >/-> colPooling.io.push
    MemM2sPipe(colPooling.io.pop) >/-> preColPoolingPop
  }

  val colPoolingPop = (pooling.height != 1) generate cloneOf(colPooling.io.pop)
  if (pooling.height != 1) {
    colPoolingPop.valid := preColPoolingPush.valid & preColPoolingPop.valid & myCnt.willOverflowIfEna
    colPoolingPop.payload := (preColPoolingPush.payload.asBits | preColPoolingPop.payload.asBits).asInstanceOf[T]
    preColPoolingPush.ready := Mux(myCnt.willOverflowIfEna, colPoolingPop.fire,
      colPoolingPush.ready & (colPoolingPush.valid | dly1MyNOfIfInc))
    preColPoolingPop.ready := Mux(myCnt.willOverflowIfEna, colPoolingPop.fire,
      colPoolingPush.ready & colPoolingPush.valid & dly1MyNOfIfInc)

    colPoolingPop >/-> io.pop
  }
}