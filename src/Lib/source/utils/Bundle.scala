import spinal.core._
import scala.language.postfixOps

case class LinkedPort[T1 <: Data, T2 <: Data](valueType: HardType[T1],
                                              linkedType: HardType[T2]) extends Bundle {
  val value = valueType()
  val linked = linkedType()
}

object LinkedPort{
  def apply[T1 <: Data, T2 <: Data](value: T1, linked: T2): LinkedPort[T1, T2] = {
    val linkedPort = LinkedPort(HardType(value), HardType(linked))
    linkedPort.value := value
    linkedPort.linked := linked
    linkedPort
  }
}

case class CounterFlag() extends Bundle {
  val willEnable = False.allowOverride().allowPruning()
  val willClear = False.allowOverride().allowPruning()
  val willOverflow = False.allowOverride().allowPruning()
  val willNotOverflow = False.allowOverride().allowPruning()
  val willOverflowIfEna = False.allowOverride().allowPruning()
  val willNotOverflowIfEna = False.allowOverride().allowPruning()
}

object CounterFlag{
  def apply(willEnable: Bool, willClear: Bool,
            willOverflow: Bool, willNotOverflow: Bool,
            willOverflowIfEna: Bool, willNotOverflowIfEna: Bool): CounterFlag = {
    val counterFlag = CounterFlag()
    counterFlag.willEnable := willEnable
    counterFlag.willClear := willClear
    counterFlag.willOverflow := willOverflow
    counterFlag.willNotOverflow := willNotOverflow
    counterFlag.willOverflowIfEna := willOverflowIfEna
    counterFlag.willNotOverflowIfEna := willNotOverflowIfEna
    counterFlag
  }
}

case class DataValidPair[T <: Data](valueType: HardType[T]) extends Bundle {
  val vld = Bool()
  val data = valueType()
}

case class ValidValuePair[T <: Data](valueType: HardType[T]) extends Bundle {
  val vld = False.allowOverride()
  val value = valueType()
  vld.allowPruning()
}

object ValidValuePair{
  def apply[T <: Data](vld: Bool, value: T): ValidValuePair[T] = {
    val validValuePair = ValidValuePair(HardType(value))
    validValuePair.vld := vld
    validValuePair.value := value
    validValuePair
  }
  def apply[T <: Data](value: T): ValidValuePair[T] = {
    val validValuePair = ValidValuePair(HardType(value))
    validValuePair.value := value
    validValuePair
  }
}