import java.io._
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Paths}
import scala.annotation.tailrec
import scala.collection.mutable.ArrayBuffer
import scala.util.Random
import scala.math._

object SparseNNUtils {
  def mergeDataByPort[T](data: Seq[Seq[T]], portList: Seq[Int]): (Seq[Seq[T]], Seq[Range], Seq[Int]) = {
    assert(data.length == portList.sum, "Data length must be equal to the sum of port list")
    portList.foldLeft((Seq[Seq[T]](), Seq[Range](), Seq[Int](), 0)) {
      case ((mergeData, rangeList, indexList, currentIndex), portSize) =>
        val nextIndex = currentIndex + portSize
        val sliceData = data.slice(currentIndex, nextIndex)
        val flattenSliceData = sliceData.flatten

        val updatedMergeData = if (flattenSliceData.nonEmpty) mergeData :+ flattenSliceData else mergeData
        val updatedIndexList = if (flattenSliceData.nonEmpty) {
          val newIndex = if (indexList.isEmpty) 0 else indexList.last + 1
          indexList ++ Seq.fill(portSize)(newIndex)
        } else indexList

        val (updatedRangeList, _) = sliceData.foldLeft((rangeList, 0)) {
          case ((acc, start), sliceSeq) =>
            val nextRange = Range(start, start + sliceSeq.length)
            (acc :+ nextRange, start + sliceSeq.length)
        }

        (updatedMergeData, updatedRangeList, updatedIndexList, nextIndex)
    } match {
      case (mergeData, rangeList, indexList, _) => (mergeData, rangeList, indexList)
    }
  }

  @tailrec
  def halfSearch(temp: Int, sum: Int, shift: Int): Int = {
    val bit = if ((temp >> shift) != 0) shift else 0
    val newTemp = temp >> bit
    val newShift = shift / 2
    val newSum = sum + bit
    if (newShift == 0) newSum
    else halfSearch(newTemp, newSum, newShift)
  }

  def howManyBits(x: Int): Int = {
    val sign = x >> 31
    val temp = if (sign < 0) ~x else x
    val sum = 2
    val shift = 16
    halfSearch(temp, sum, shift)
  }

  def howManyBits(x: BigInt): Int = {
    if (x == 0) {
      1
    } else if (x > 0) {
      x.bitLength + 1
    } else {
      (-x - 1).bitLength + 1
    }
  }

  def toBinaryString(n: Int, length: Int): String = {
    val binary = n.toBinaryString
    "0" * (length - binary.length) + binary
  }

  def roundUpToNextEven(x: Int): Int = {
    if (x % 2 == 0) x else x + 1
  }

  def seqElemWidth(seq: Seq[Any]): Int = {
    seq.flatMap {
      case subSeq: Seq[_] => Some(seqElemWidth(subSeq))
      case elem => Some(elem.toString.length)
    }.reduceOption(_ max _) getOrElse 0
  }

  def seqMaxDepth(seq: Seq[Any]): Int = {
    def maxDepthRec(subSeq: Seq[Any], currentDepth: Int): Int = {
      subSeq.foldLeft(currentDepth) { (maxDepthSoFar, elem) =>
        elem match {
          case nestedSeq: Seq[_] =>
            val depthOfNestedSeq = maxDepthRec(nestedSeq, currentDepth + 1)
            Math.max(maxDepthSoFar, depthOfNestedSeq)
          case _ => maxDepthSoFar
        }
      }
    }
    maxDepthRec(seq, 0)
  }

  def any2Seq(any: Any): Any = any match {
    case arr: Array[_] => arr.toSeq.map(any2Seq)
    case seq: Seq[_] => seq.map(any2Seq)
    case lst: List[_] => lst.map(any2Seq)
    case vec: Vector[_] => vec.map(any2Seq)
    case set: Set[_] => set.toSeq.map(any2Seq)
    case map: Map[_, _] => map.toSeq.map { case (k, v) => (any2Seq(k), any2Seq(v)) }
    case other => other
  }

  def printSeq(seq: Seq[Any], depth: Int = 0): Unit = {
    val processedSeq = seq.map(any2Seq)
    val colWidth = seqElemWidth(processedSeq)
    val maxDepth = seqMaxDepth(processedSeq)

    def printSeqRec(seq: Seq[Any], depth: Int, colWidth: Int, maxDepth: Int,
                    only1Element: Boolean = true, isFirstElement: Boolean = true, isLastElement: Boolean = true): Unit = {
      seq match {
        case subSeq: Seq[_] if subSeq.headOption.exists(_.isInstanceOf[Seq[_]]) =>
          print((" " * (if (isFirstElement) 0 else depth)) + "[")
          subSeq.zipWithIndex.foreach { case (sub, i) =>
            printSeqRec(sub.asInstanceOf[Seq[Any]], depth + 1, colWidth, maxDepth, subSeq.size == 1, i == 0, i == subSeq.size - 1)
          }
          print("]")
          if (!isLastElement) {
            println()
            if (!only1Element) (maxDepth until depth by -1).foreach(_ => println())
          }
        case subSeq: Seq[_] =>
          val formattedSeq = subSeq.toSeq.map(_.toString.reverse.padTo(colWidth, ' ').reverse.mkString)
          val prefix = if (!isFirstElement) " " * depth else ""
          val postfix = if (isLastElement || only1Element) "" else System.lineSeparator()
          print(s"$prefix[${formattedSeq.mkString(" ")}]$postfix")
        case _ =>
          assert(assertion = false, "Should not reach here")
      }
    }

    printSeqRec(processedSeq, depth, colWidth, maxDepth)
    println()
  }

  def seq2Str(seq: Seq[Any], depth: Int = 0): String = {
    val colWidth = seqElemWidth(seq)
    val maxDepth = seqMaxDepth(seq)
    val sb = new StringBuilder

    def seq2StrRec(seq: Seq[Any], depth: Int, colWidth: Int, maxDepth: Int,
                    only1Element: Boolean = true, isFirstElement: Boolean = true, isLastElement: Boolean = true): StringBuilder = {
      seq match {
        case subSeq: Seq[_] if subSeq.headOption.exists(_.isInstanceOf[Seq[_]]) =>
          sb.append(" " * (if (isFirstElement) 0 else depth)).append("[")
          subSeq.zipWithIndex.foreach { case (sub, i) =>
            seq2StrRec(sub.asInstanceOf[Seq[Any]], depth + 1, colWidth, maxDepth, subSeq.size == 1, i == 0, i == subSeq.size - 1)
          }
          sb.append("]")
          if (!isLastElement) {
            sb.append("\n")
            if (!only1Element) (maxDepth until depth by -1).foreach(_ => sb.append("\n"))
          }
          sb
        case subSeq: Seq[_] =>
          val formattedSeq = subSeq.map(_.toString.reverse.padTo(colWidth, ' ').reverse.mkString)
          val prefix = if (!isFirstElement) " " * depth else ""
          val postfix = if (isLastElement || only1Element) "" else System.lineSeparator()
          sb.append(s"$prefix[${formattedSeq.mkString(" ")}]$postfix")
          sb
        case _ =>
          assert(assertion = false, "Should not reach here")
          sb
      }
    }

    seq2StrRec(seq, depth, colWidth, maxDepth)
    sb.toString()
  }

  def randomUBigInt(width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val maxValue = BigInt(2).pow(width) - 1
    BigInt(Random.nextLong()).abs % (maxValue + 1)
  }

  def randomSBigInt(width: Int): BigInt = {
    if (width <= 0) {
      throw new IllegalArgumentException("Width must be a positive integer")
    }
    val maxPositive = BigInt(2).pow(width - 1) - 1
    val minNegative = -BigInt(2).pow(width - 1)
    val range = maxPositive - minNegative + 1
    BigInt(Random.nextLong()).abs % range + minNegative
  }

  def randomUInt(width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val maxValue = (1 << width) - 1
    Random.nextInt(maxValue + 1)
  }

  def randomSInt(width: Int): Int = {
    if (width <= 0 || width > 31) {
      throw new IllegalArgumentException("Width must be a positive integer and less than 32")
    }
    val maxPositive = (1 << (width - 1)) - 1
    val minNegative = -(1 << (width - 1))
    val range = maxPositive.toLong - minNegative.toLong + 1
    (Random.nextLong().abs % range + minNegative).toInt
  }

  def randomPick[T](chance: Double, value1: T, value2: T): T = {
    require(chance >= 0.0 && chance <= 1.0, "Chance must be between 0.0 and 1.0")
    if (Random.nextDouble() < chance) value1 else value2
  }

  def expandSeq[T](seq: Seq[Any], targetDimensions: Seq[Int], fillElement: T, currentDepth: Int = 0): Seq[Any] = {
    if (currentDepth >= targetDimensions.length) return seq

    def adjustElement(elem: Any, depth: Int): Any = elem match {
      case s: Seq[_] if depth < targetDimensions.length - 1 => expandSeq(s, targetDimensions, fillElement, depth + 1)
      case s: Seq[_] => s
      case _ if depth < targetDimensions.length - 1 => expandSeq(Seq(elem), targetDimensions, fillElement, depth + 1)
      case _ => elem
    }

    if (seq.length > targetDimensions(currentDepth)) {
      throw new IllegalArgumentException(s"Target dimension at depth $currentDepth is smaller than the original dimension.")
    }

    val currentLevelExpanded = seq.map(adjustElement(_, currentDepth)) ++
      Seq.fill(targetDimensions(currentDepth) - seq.length)(
        if (currentDepth < targetDimensions.length - 1)
          expandSeq(Seq.empty[Any], targetDimensions, fillElement, currentDepth + 1)
        else
          fillElement
      )

    if (currentDepth == 0 && currentLevelExpanded.length < targetDimensions(currentDepth)) {
      if (currentLevelExpanded.length > targetDimensions(currentDepth)) {
        throw new IllegalArgumentException(s"Dimension mismatch at depth $currentDepth: target dimension is smaller than the seq's dimension.")
      }
      currentLevelExpanded ++ Seq.fill(targetDimensions(currentDepth) - currentLevelExpanded.length)(
        expandSeq(Seq.empty, targetDimensions, fillElement, currentDepth + 1)
      )
    } else {
      currentLevelExpanded
    }
  }

  def seq2Int(binarySeq: Seq[Int], unsigned: Boolean = false): Int = {
    if (binarySeq.exists(bit => bit != 0 && bit != 1)) {
      throw new IllegalArgumentException("Seq contains elements other than 0 or 1")
    }
    if (unsigned) {
      binarySeq.reverse.foldLeft(0)((acc, bit) => (acc << 1) | bit)
    } else {
      val signBit = binarySeq.last
      val temp = binarySeq.init.reverse.foldLeft(0)((acc, bit) => (acc << 1) | bit)
      (-signBit << (binarySeq.length - 1)) | temp
    }
  }

  def seq2BigInt(binarySeq: Seq[Int], unsigned: Boolean = false): BigInt = {
    if (binarySeq.exists(bit => bit != 0 && bit != 1)) {
      throw new IllegalArgumentException("Seq contains elements other than 0 or 1")
    }
    if (unsigned) {
      binarySeq.reverse.foldLeft(BigInt(0))((acc, bit) => (acc << 1) | bit)
    } else {
      val signBit = BigInt(binarySeq.last)
      val temp = binarySeq.init.reverse.foldLeft(BigInt(0))((acc, bit) => (acc << 1) | bit)
      (-signBit << (binarySeq.length - 1)) | temp
    }
  }

  def seqShape(seq: Seq[Any]): Seq[Int] = {
    @tailrec
    def exploreShape(s: Seq[Any], acc: Seq[Int] = Seq.empty): Seq[Int] = s.headOption match {
      case Some(subSeq: Seq[_]) => exploreShape(subSeq, acc :+ s.length)
      case _ => acc :+ s.length
    }

    exploreShape(seq)
  }

  def saveSeq(data: Seq[Any], filePath: String): Unit = {
    val oos = new ObjectOutputStream(new FileOutputStream(filePath))
    try {
      oos.writeObject(data)
    } finally {
      oos.close()
    }
  }

  def readSeq(filePath: String): Seq[Any] = {
    val ois = new ObjectInputStream(new FileInputStream(filePath))
    try {
      ois.readObject().asInstanceOf[Seq[Any]]
    } finally {
      ois.close()
    }
  }

  def readSeqFromBinaryFile(path: String): (Seq[Int], Seq[Int]) = {
    val file = new File(path)
    val absoluteFilePath = if (file.isAbsolute) path else file.getAbsolutePath

    val bytes = Files.readAllBytes(Paths.get(absoluteFilePath))
    val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

    val nDims = buffer.getInt
    val dims = Seq.fill(nDims)(buffer.getInt)
    val dataSize = dims.product
    val data = Seq.fill(dataSize)(buffer.getInt)

    (dims, data)
  }

  def seqReshape(seq: Seq[Any], dims: Seq[Int]): Seq[Any] = {
    def flattenSeq(s: Seq[Any]): Seq[Any] = s.flatMap {
      case subSeq: Seq[_] => flattenSeq(subSeq)
      case other => Seq(other)
    }

    def helper(flatSeq: Seq[Any], dims: Seq[Int]): Seq[Any] = {
      dims match {
        case Seq() => flatSeq
        case Seq(len) => flatSeq
        case _ =>
          val groupSize = flatSeq.length / dims.head
          flatSeq.grouped(groupSize).toList.map(subSeq => helper(subSeq, dims.tail))
      }
    }

    val flatSeq = flattenSeq(seq)
    helper(flatSeq, dims)
  }

}
