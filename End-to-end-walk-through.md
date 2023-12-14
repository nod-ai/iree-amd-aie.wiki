Welcome to the iree-amd-aie wiki!

Custom Dispatches
The below gist is a simple example showing how externally written kernels can be plugged into IREE. Further examples and details can be found here:

https://github.com/openxla/iree/tree/main/samples/custom_dispatch
vulkan, cpu, cuda examples

### Onnx Conversion

- Ingesting ONNX models we are able to use the [onnx_importer](https://github.com/llvm/torch-mlir/blob/main/docs/importers/onnx_importer.md)
- Handles the conversion from the ONNX binary format to a series of MLIR operations
- Each ONNX operation is loaded a `torch.operator` treating the ONNX op as a custom op

```
func.func @test_transpose_default(%arg0: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[4,3,2],f32> attributes {
                       torch.onnx_meta.ir_version = 7 : si64,
                       torch.onnx_meta.opset_version = 13 : si64 } {
  %0 = torch.operator "onnx.Transpose"(%arg0) : (!torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[4,3,2],f32>
  return %0 : !torch.vtensor<[4,3,2],f32>
}
```

- Once ingested these ONNX operations can be converted to native Torch operators
- This allows further lowering towards existing backends using the torch conversion operations
- `torch-mlir-opt input.mlir --convert-torch-onnx-to-torch`

```
func.func @test_transpose_default(%arg0: !torch.vtensor<[2,3,4],f32>) -> !torch.vtensor<[4,3,2],f32> {
  %int0 = torch.constant.int 0
  %int2 = torch.constant.int 2
  %0 = torch.aten.transpose.int %arg0, %int0, %int2 : !torch.vtensor<[2,3,4],f32>, !torch.int, !torch.int -> !torch.vtensor<[4,3,2],f32>
  return %0 : !torch.vtensor<[4,3,2],f32>
}
```


- The IR can be further converted to `linalg` using the `torch-to-linalg` conversion pipeline
- This representation migrates away from `torch` specific behavior to a general computational format independent of source framework
- `torch-mlir-opt input.mlir --convert-torch-to-linalg --torch-func-backend-type-conversion --cse --canonicalize --torch-finalizing-backend-type-conversion`

```
#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1, d0)>
func.func @test_transpose_default(%arg0: tensor<2x3x4xf32>) -> tensor<4x3x2xf32> attributes {torch.onnx_meta.ir_version = 7 : si64, torch.onnx_meta.opset_version = 13 : si64} {
  %0 = tensor.empty() : tensor<4x3x2xf32>
  %1 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<2x3x4xf32>) outs(%0 : tensor<4x3x2xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<4x3x2xf32>
  return %1 : tensor<4x3x2xf32>
}
```
