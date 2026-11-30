import spinal.core._
import spinal.lib._

import scala.language.postfixOps

object HistoryInit {
  def apply[T <: Data](that: T, length: Int, when: Bool = null, flush: Bool = null, init: Seq[T] = Nil): Vec[T] = {
    assert(init.isEmpty || init.length == length - 1, "The length of init should be length - 1")
    def builder(that: T, left: Int, init: Seq[T]): List[T] = {
      left match {
        case 0 => Nil
        case 1 => that :: Nil
        case _ => that :: builder({
          val initValue = if (init == Nil) that.getZero else init(length - left)
          if (when != null) {
            if (flush != null) {
              RegNextWhen(Mux(flush, initValue, that), when | flush, init = initValue)
            } else {
              RegNextWhen(that, when, init = initValue)
            }
          } else {
            if (flush != null) {
              RegNext(Mux(flush, initValue, that), init = initValue)
            } else {
              RegNext(that, init = initValue)
            }
          }
        }, left - 1, init)
      }
    }

    val inputBuffer = cloneOf(that)
    inputBuffer := that
    Vec(builder(inputBuffer, length, init))
  }

  def slice[T <: Data](that: T, range: Range, when: Bool, flush: Bool, init: Seq[T]): Vec[T] = {
    val ret = Vec(cloneOf(that), range.length)
    (ret, HistoryInit(that, range.high + 1, when, flush, init).drop(range.low)).zipped.foreach(_ := _)
    ret
  }

}
