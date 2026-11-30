import scala.math._

trait BasicNodeTrait {
  def vMemWidth: Int
  def step: Int
  require(vMemWidth > 0 && step > 0, "vMemWidth and step must be greater than 0")
}

trait NodeTrait[T] extends BasicNodeTrait {
  def threshold: T
  def reset: Int
}

case class NoFireNode(vMemWidth: Int, step: Int = 4) extends BasicNodeTrait

case class IFNode(vMemWidth: Int, threshold: Int, step: Int = 4, reset: Int = 0) extends NodeTrait[Int]

case class VectorIFNode(vMemWidth: Int, threshold: Seq[Int],
                        step: Int = 4, reset: Int = 0) extends NodeTrait[Seq[Int]]

case class MatrixIFNode(vMemWidth: Int, threshold: Seq[Seq[Int]],
                        step: Int = 4, reset: Int = 0) extends NodeTrait[Seq[Seq[Int]]]

case class LIFNode(vMemWidth: Int, threshold: Int, step: Int = 4,
                   tau: Int = 2, reset: Int = 0) extends NodeTrait[Int]

case class VectorLIFNode(vMemWidth: Int, threshold: Seq[Int], step: Int = 4,
                         tau: Int = 2, reset: Int = 0) extends NodeTrait[Seq[Int]]

case class MatrixLIFNode(vMemWidth: Int, threshold: Seq[Seq[Int]], step: Int = 4,
                         tau: Int = 2, reset: Int = 0) extends NodeTrait[Seq[Seq[Int]]]

case class Kernel(width: Int, height: Int, channelIn: Int = 1, channelOut: Int = 1){
  require(width > 0 && height > 0 && channelIn > 0 && channelOut > 0, "Kernel parameters must be greater than 0")
  def size: Int = height * width * channelIn * channelOut
  def cube: Int = height * width * channelIn
  def area: Int = height * width
}

case class FMap(width: Int, height: Int, channel: Int = 1){
  require(width > 0 && height > 0 && channel > 0)
  def size: Int = height * width * channel
  def area: Int = height * width
}

case class Pooling(width: Int, height: Int){
  require(width > 0 && height > 0)
  def area: Int = height * width
}

object Pooling {
  def apply(uniform: Int): Pooling = new Pooling(uniform, uniform)
  def apply(pooling: (Int, Int)): Pooling = new Pooling(pooling._1, pooling._2)
}

case class Padding(left: Int, right: Int, up: Int, down: Int, elem: Int = 0) {
  require(up >= 0 && down >= 0 && left >= 0 && right >= 0, "Padding values must be non-negative")
}

object Padding {
  def apply(uniform: Int): Padding = {
    new Padding(uniform, uniform, uniform, uniform)
  }

  def apply(uniform: Int, elem: Int): Padding = {
    new Padding(uniform, uniform, uniform, uniform, elem)
  }

  def apply(horizontalVertical: (Int, Int)): Padding = {
    new Padding(horizontalVertical._2, horizontalVertical._2, horizontalVertical._1, horizontalVertical._1)
  }

  def apply(horizontalVertical: (Int, Int), elem: Int): Padding = {
    new Padding(horizontalVertical._2, horizontalVertical._2, horizontalVertical._1, horizontalVertical._1, elem)
  }

  def apply(padding: (Int, Int, Int, Int)): Padding = {
    new Padding(padding._1, padding._2, padding._3, padding._4)
  }

  def apply(left: Int, right: Int, up: Int, down: Int): Padding = {
    new Padding(left, right, up, down)
  }

  def apply(padding: (Int, Int, Int, Int), elem: Int): Padding = {
    new Padding(padding._1, padding._2, padding._3, padding._4, elem)
  }
}

case class Layer(method: String, kernel: Kernel, node: BasicNodeTrait,
                 padding: Padding, pooling: Pooling, stride: Int = 1) {
  def paddedFMap(inputFMap: FMap): FMap = {
    FMap(
      inputFMap.width + padding.left + padding.right,
      inputFMap.height + padding.up + padding.down,
      inputFMap.channel
    )
  }
  def activationFMap(inputFMap: FMap): FMap = {
    val paddedWidth = inputFMap.width + padding.left + padding.right
    val paddedHeight = inputFMap.height + padding.up + padding.down
    FMap(
      (paddedWidth - kernel.width) / stride + 1,
      (paddedHeight - kernel.height) / stride + 1,
      kernel.channelOut
    )
  }
  def outputFMap(inputFMap: FMap): FMap = {
    val paddedWidth = inputFMap.width + padding.left + padding.right
    val paddedHeight = inputFMap.height + padding.up + padding.down
    FMap(
      ((paddedWidth - kernel.width) / stride + 1) / pooling.width,
      ((paddedHeight - kernel.height) / stride + 1) / pooling.height,
      kernel.channelOut
    )
  }
}

object Layer {
  def apply(method: String, kernel: Kernel, node: BasicNodeTrait): Layer = {
    new Layer(method, kernel, node, Padding(0), Pooling(1, 1))
  }

  def apply(method: String, kernel: Kernel, node: BasicNodeTrait, padding: Padding): Layer = {
    new Layer(method, kernel, node, padding, Pooling(1, 1))
  }

  def apply(method: String, kernel: Kernel, node: BasicNodeTrait, padding: Padding, stride: Int): Layer = {
    new Layer(method, kernel, node, padding, Pooling(1, 1), stride)
  }

  def apply(method: String, kernel: Kernel, node: BasicNodeTrait, pooling: Pooling): Layer = {
    new Layer(method, kernel, node, Padding(0), pooling)
  }

  def apply(method: String, kernel: Kernel, node: BasicNodeTrait, pooling: Pooling, stride: Int): Layer = {
    new Layer(method, kernel, node, Padding(0), pooling, stride)
  }

  def apply(method: String, kernel: Kernel, node: BasicNodeTrait, padding: Padding, pooling: Pooling): Layer = {
    new Layer(method, kernel, node, padding, pooling)
  }
}

object Conv2d {
  def apply(kernel: Kernel, node: BasicNodeTrait): Layer = {
    val padding = Padding((kernel.width / 2, kernel.height / 2))
    val layer = new Layer("Conv2d", kernel, node, padding, Pooling(1, 1))
    layer
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, stride: Int): Layer = {
    val padding = Padding((kernel.width / 2, kernel.height / 2))
    new Layer("Conv2d", kernel, node, padding, Pooling(1, 1), stride)
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, padding: Padding): Layer = {
    new Layer("Conv2d", kernel, node, padding, Pooling(1, 1))
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, padding: Padding, stride: Int): Layer = {
    new Layer("Conv2d", kernel, node, padding, Pooling(1, 1), stride)
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, pooling: Pooling): Layer = {
    val padding = Padding((kernel.width / 2, kernel.height / 2))
    new Layer("Conv2d", kernel, node, padding, pooling)
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, pooling: Pooling, stride: Int): Layer = {
    val padding = Padding((kernel.width / 2, kernel.height / 2))
    new Layer("Conv2d", kernel, node, padding, pooling, stride)
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, padding: Padding, pooling: Pooling, stride: Int): Layer = {
    new Layer("Conv2d", kernel, node, padding, pooling, stride)
  }
}

object Linear {
  def apply(kernel: Kernel, node: BasicNodeTrait): Layer = {
    new Layer("Linear", kernel, node, Padding(0), Pooling(1, 1))
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, padding: Padding): Layer = {
    new Layer("Linear", kernel, node, padding, Pooling(1, 1))
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, pooling: Pooling): Layer = {
    new Layer("Linear", kernel, node, Padding(0), pooling)
  }

  def apply(kernel: Kernel, node: BasicNodeTrait, padding: Padding, pooling: Pooling): Layer = {
    new Layer("Linear", kernel, node, padding, pooling)
  }
}

case class LayerInfo(inputFMap: FMap, paddedFMap: FMap, activationFMap: FMap, outputFMap: FMap, method: String,
                     kernel: Kernel, node: BasicNodeTrait, padding: Padding, pooling: Pooling, stride: Int)

object NetworkBuilder {
  def apply(inputFMap: FMap, layers: Seq[Layer]): Seq[LayerInfo] = {
    if (layers.isEmpty) {
      Seq.empty
    } else {
      assert(inputFMap.channel == layers.head.kernel.channelIn,
        "The input channel must be equal to the first layer's input channel")
      val layer = layers.head
      val paddedFMap = layer.paddedFMap(inputFMap)
      val activationFMap = layer.activationFMap(inputFMap)
      val outputFMap = layer.outputFMap(inputFMap)
      val firstLayerInfo = LayerInfo(inputFMap, paddedFMap, activationFMap, outputFMap,
        layer.method, layer.kernel, layer.node, layer.padding, layer.pooling, layer.stride)

      layers.tail.scanLeft(firstLayerInfo) { (prevLayerInfo, layer) =>
        val paddedFMap = layer.paddedFMap(prevLayerInfo.outputFMap)
        val activationFMap = layer.activationFMap(prevLayerInfo.outputFMap)
        val outputFMap = layer.outputFMap(prevLayerInfo.outputFMap)
        LayerInfo(prevLayerInfo.outputFMap, paddedFMap, activationFMap, outputFMap,
          layer.method, layer.kernel, layer.node, layer.padding, layer.pooling, layer.stride)
      }
    }
  }
}

