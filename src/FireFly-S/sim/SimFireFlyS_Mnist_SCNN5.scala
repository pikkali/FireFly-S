import FireFlySSimRunner.LayerSpec

/**
 * End-to-end Verilator verification for SCNN5 on MNIST (Tables II & VI in FireFly-S TCAS-I 2025).
 * Loads the trained 4-bit quantized sparse weights and real test inputs from `data/params/scnn5_mnist.tar.gz`.
 */
object SimFireFlyS_Mnist_SCNN5 {

  def main(args: Array[String]): Unit = {
    val opts = FireFlySSimRunner.parseArgs(
      args,
      defaultBatch = 8,
      defaultParamArchive = Some("data/params/scnn5_mnist.tar.gz"),
      defaultWeightSparsity = 0.938,
      defaultFireRate = 0.12
    )

    val specs = Seq(
      LayerSpec(3, 3,  8, 14, pooling = Pooling(2, 2)),
      LayerSpec(3, 3, 14, 25, padding = Some(Padding(2)), pooling = Pooling(2, 2), stride = 1),
      LayerSpec(3, 3, 25, 60),
      LayerSpec(3, 3, 60, 56, pooling = Pooling(2, 2)),
      LayerSpec(4, 4, 56, 10, isLinear = true, outVMemWidth = 11)
    )

    FireFlySSimRunner.run(
      designName = "FireFlyS_Mnist_SCNN5",
      inputFMap = FMap(28, 28, 8),
      layerSpecs = specs,
      parallelCo = Seq(14, 25, 20, 14, 5),
      step = 4,
      opts = opts
    )
  }
}
