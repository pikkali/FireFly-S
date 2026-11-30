import spinal.core._
import spinal.lib._

import scala.language.postfixOps

object AnyMemReadSync {
  // Single Memory with Read(No Linked Data)(Have Been Tested)
  def apply[T1 <: Data, T2 <: Data](mem: Mem[T1], rCmd: Stream[T2]): Stream[T1] = {
    val ret = Stream(mem.wordType)
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    ret.payload := mem.readSync(
      address = rCmd.payload.asBits.asUInt.resized,
      enable = rCmd.ready
    )

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret
  }

  def apply[T1 <: Data, T2 <: Data](mem: Mem[T1], rCmd: Flow[T2]): Flow[T1] = {
    val ret = Flow(mem.wordType)
    val retValid = RegNext(rCmd.valid, False)
    ret.payload := mem.readSync(
      address = rCmd.payload.asBits.asUInt.resized,
    )

    ret.valid := retValid
    ret
  }

  // Single Memory with Read(with Linked Data)(Have Been Tested)
  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Mem[T1], linkedData: T2, rCmd: Stream[T3]): Stream[LinkedPort[T1, T2]] = {
    val ret = Stream(LinkedPort(mem.wordType, linkedData))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    val retLinked = RegNextWhen(linkedData, rCmd.ready)
    ret.value := mem.readSync(
      address = rCmd.payload.asBits.asUInt.resized,
      enable = rCmd.ready
    )

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Mem[T1], linkedData: T2, rCmd: Flow[T3]): Flow[LinkedPort[T1, T2]] = {
    val ret = Flow(LinkedPort(mem.wordType, linkedData))
    val retValid = RegNext(rCmd.valid, False)
    val retLinked = RegNext(linkedData)
    ret.value := mem.readSync(
      address = rCmd.payload.asBits.asUInt.resized,
    )

    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  // Multiple Memories with Read(Have Been Tested)
  // Same Read Address, No Linked Data, 0000
  def fork[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], rCmd: Stream[T2]): Stream[Vec[T1]] = {
    val ret = Stream(Vec(mem.head.wordType, mem.length))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    for (i <- mem.indices) {
      ret.payload(i) := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret
  }

  def fork[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], rCmd: Flow[T2]): Flow[Vec[T1]] = {
    val ret = Flow(Vec(mem.head.wordType, mem.length))
    val retValid = RegNext(rCmd.valid, False)
    for (i <- mem.indices) {
      ret.payload(i) := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized
      )
    }

    ret.valid := retValid
    ret
  }

  // Multiple Memories with Read and Write(Have Been Tested)
  // Same Read Address, With Linked Data(Single), 0001
  def fork[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: T2, rCmd: Stream[T3]): Stream[LinkedPort[Vec[T1], T2]] = {
    val ret = Stream(LinkedPort(Vec(mem.head.wordType, mem.length), HardType(linkedData)))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    val retLinked = RegNextWhen(linkedData, rCmd.ready)
    for (i <- mem.indices) {
      ret.value(i) := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  def fork[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: T2, rCmd: Flow[T3]): Flow[LinkedPort[Vec[T1], T2]] = {
    val ret = Flow(LinkedPort(Vec(mem.head.wordType, mem.length), HardType(linkedData)))
    val retValid = RegNext(rCmd.valid, False)
    val retLinked = RegNext(linkedData)
    for (i <- mem.indices) {
      ret.value(i) := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized
      )
    }

    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  // Multiple Memories with Read and Write(Have Been Tested)
  // Same Read Address, With Linked Data(Multi), 0001
  def fork[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: Vec[T2], rCmd: Stream[T3]): Stream[Vec[LinkedPort[T1, T2]]] = {
    val ret = Stream(Vec(LinkedPort(mem.head.wordType, HardType(linkedData.head)), mem.length))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    val retLinked = RegNextWhen(linkedData, rCmd.ready)
    for (i <- mem.indices) {
      ret.payload(i).linked := retLinked(i)
      ret.payload(i).value := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret
  }

  def fork[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: Vec[T2], rCmd: Flow[T3]): Flow[Vec[LinkedPort[T1, T2]]] = {
    val ret = Flow(Vec(LinkedPort(mem.head.wordType, HardType(linkedData.head)), mem.length))
    val retValid = RegNext(rCmd.valid, False)
    val retLinked = RegNext(linkedData)
    for (i <- mem.indices) {
      ret.payload(i).linked := retLinked(i)
      ret.payload(i).value := mem(i).readSync(
        address = rCmd.payload.asBits.asUInt.resized,
      )
    }

    ret.valid := retValid
    ret
  }

  // Multiple Memories with Read and Write(Have Been Tested)
  // Different Read Address, No Linked Data, 1000
  def apply[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], rCmd: Stream[Vec[T2]]): Stream[Vec[T1]] = {
    val ret = Stream(Vec(mem.head.wordType, mem.length))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    for (i <- mem.indices) {
      ret.payload(i) := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret
  }

  def apply[T1 <: Data, T2 <: Data](mem: Seq[Mem[T1]], rCmd: Flow[Vec[T2]]): Flow[Vec[T1]] = {
    val ret = Flow(Vec(mem.head.wordType, mem.length))
    val retValid = RegNext(rCmd.valid, False)
    for (i <- mem.indices) {
      ret.payload(i) := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized
      )
    }

    ret.valid := retValid
    ret
  }

  // Multiple Memories with Read and Write(Have Been Tested)
  // Different Read Address, With Linked Data(Single), 1001
  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: T2, rCmd: Stream[Vec[T3]]): Stream[LinkedPort[Vec[T1], T2]] = {
    val ret = Stream(LinkedPort(Vec(mem.head.wordType, mem.length), HardType(linkedData)))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    val retLinked = RegNextWhen(linkedData, rCmd.ready)
    for (i <- mem.indices) {
      ret.value(i) := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: T2, rCmd: Flow[Vec[T3]]): Flow[LinkedPort[Vec[T1], T2]] = {
    val ret = Flow(LinkedPort(Vec(mem.head.wordType, mem.length), HardType(linkedData)))
    val retValid = RegNext(rCmd.valid, False)
    val retLinked = RegNext(linkedData)
    for (i <- mem.indices) {
      ret.value(i) := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized
      )
    }

    ret.valid := retValid
    ret.linked := retLinked
    ret
  }

  // Multiple Memories with Read and Write(Have Been Tested)
  // Different Read Address, With Linked Data(Multi), 1001
  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: Vec[T2], rCmd: Stream[Vec[T3]]): Stream[Vec[LinkedPort[T1, T2]]] = {
    val ret = Stream(Vec(LinkedPort(mem.head.wordType, HardType(linkedData.head)), mem.length))
    val retValid = RegNextWhen(rCmd.valid, rCmd.ready, False)
    val retLinked = RegNextWhen(linkedData, rCmd.ready)
    for (i <- mem.indices) {
      ret.payload(i).linked := retLinked(i)
      ret.payload(i).value := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized,
        enable = rCmd.ready
      )
    }

    rCmd.ready := ret.isFree
    ret.valid := retValid
    ret
  }

  def apply[T1 <: Data, T2 <: Data, T3 <: Data](mem: Seq[Mem[T1]], linkedData: Vec[T2], rCmd: Flow[Vec[T3]]): Flow[Vec[LinkedPort[T1, T2]]] = {
    val ret = Flow(Vec(LinkedPort(mem.head.wordType, HardType(linkedData.head)), mem.length))
    val retValid = RegNext(rCmd.valid, False)
    val retLinked = RegNext(linkedData)
    for (i <- mem.indices) {
      ret.payload(i).linked := retLinked(i)
      ret.payload(i).value := mem(i).readSync(
        address = rCmd.payload(i).asBits.asUInt.resized
      )
    }

    ret.valid := retValid
    ret
  }

}
