import spinal.core._
import spinal.lib._
import scala.language.postfixOps

object MemM2sPipe {
  def apply[T <: Data](input: Stream[T]): Stream[T] = {
    val ret = cloneOf(input)
    val payloadDly = RegNext(input.payload)
    val fireDly = RegNext(input.fire, False)
    val validHold = Reg(Bool(), False)
    val payloadHold = RegNextWhen(payloadDly, fireDly & (!ret.ready))
    when(ret.ready) {
      validHold.clear()
    } elsewhen (fireDly & (!ret.ready)) {
      validHold.set()
    }
    ret.valid := validHold || fireDly
    ret.payload := Mux(validHold, payloadHold, payloadDly)
    input.ready := ret.isFree
    ret
  }

  def apply[T <: Data](input: Flow[T]): Flow[T] = {
    val ret = cloneOf(input)
    ret.valid := RegNext(input.valid, False)
    ret.payload := RegNext(input.payload)
    ret
  }
}
