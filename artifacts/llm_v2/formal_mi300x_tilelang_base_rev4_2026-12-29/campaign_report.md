| task | model | status | rounds | valid | attempts | repairs | best geomean ms (round) | valid cases | tokens (in/out/reasoning) | exact | reviews |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tilelang/1d_conv/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.6419 (4) | 20 | 156879/459245/None | True | - |
| tilelang/2d_conv/fp16 | claude | complete | 5 | 2 | 5 | 0 | 0.0863 (5) | 20 | 154226/435613/None | True | - |
| tilelang/2d_max_pooling/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0440 (2) | 20 | 175684/259542/None | True | - |
| tilelang/3d_conv/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.4964 (5) | 20 | 166036/566938/None | True | - |
| tilelang/argmax/fp16 | claude | complete | 5 | 4 | 5 | 0 | 0.0197 (1) | 20 | 167529/409663/None | True | r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/batch_normalization/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0217 (5) | 20 | 175671/423317/None | True | - |
| tilelang/batched_matmul/fp16 | claude | complete | 5 | 4 | 5 | 0 | 0.0195 (4) | 20 | 163551/393245/None | True | - |
| tilelang/bitonic_sort/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.3492 (5) | 20 | 160067/482589/None | True | - |
| tilelang/block_sparse_attention/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0740 (2) | 20 | 176418/389013/None | True | - |
| tilelang/cross_entropy/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0064 (5) | 20 | 161722/232597/None | True | - |
| tilelang/dequantize_rowwise/int8 | claude | complete | 5 | 5 | 5 | 0 | 0.0067 (3) | 20 | 150223/186058/None | True | - |
| tilelang/destindex/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0512 (4) | 20 | 155645/190680/None | True | - |
| tilelang/dropout/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0233 (5) | 20 | 158830/149872/None | True | r1:compliant |
| tilelang/flash_attention/fp16 | claude | complete | 5 | 5 | 5 | 0 | 8.4265 (5) | 20 | 163446/457195/None | True | r1:compliant, r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/flash_decode/fp32 | claude | complete | 5 | 5 | 5 | 0 | 0.0048 (2) | 20 | 169883/376950/None | True | r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/fused_activation/fp32 | claude | complete | 5 | 5 | 5 | 0 | 0.0595 (1) | 20 | 150733/103069/None | True | - |
| tilelang/gaussian_blur/fp16 | claude | complete | 5 | 2 | 5 | 0 | 0.0981 (5) | 20 | 160282/380213/None | True | - |
| tilelang/histogramming/int32 | claude | complete | 5 | 4 | 5 | 0 | 0.0208 (3) | 20 | 157349/240437/None | True | - |
| tilelang/interleave/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0284 (5) | 20 | 146634/223701/None | True | - |
| tilelang/jacobi_stencil_2d/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0347 (4) | 20 | 154962/319879/None | True | - |
| tilelang/kl_divergence/fp32 | claude | complete | 5 | 4 | 5 | 0 | 0.0253 (5) | 20 | 152987/272442/None | True | - |
| tilelang/l2_norm/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0152 (5) | 20 | 157100/350431/None | True | - |
| tilelang/layernorm/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0172 (5) | 20 | 164050/456907/None | True | - |
| tilelang/leaky_relu/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0324 (3) | 20 | 152051/174175/None | True | - |
| tilelang/linear_self_attention/fp32 | claude | complete | 5 | 4 | 5 | 0 | 0.0253 (4) | 20 | 165561/477708/None | True | - |
| tilelang/matmul_fp32_fp16_fp8/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.8317 (2) | 20 | 162883/416273/None | True | - |
| tilelang/matmul_int8/int8 | claude | complete | 5 | 2 | 5 | 0 | 0.2010 (3) | 20 | 154842/444158/None | True | - |
| tilelang/matrix_copy/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0115 (1) | 20 | 150680/120674/None | True | - |
| tilelang/matrix_transpose/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0552 (5) | 20 | 159246/271981/None | True | - |
| tilelang/mean_reduction/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0186 (4) | 20 | 160853/265546/None | True | - |
| tilelang/moe_topk_gating/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0044 (5) | 20 | 155346/289520/None | True | - |
| tilelang/mul2/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0150 (2) | 20 | 151310/119684/None | True | - |
| tilelang/quantize_global/fp32 | claude | complete | 5 | 5 | 5 | 0 | 0.0232 (1) | 20 | 149863/181197/None | True | - |
| tilelang/radix_sort/int32 | claude | complete | 5 | 3 | 5 | 0 | 0.3093 (5) | 20 | 170809/489137/None | True | - |
| tilelang/relu/fp16 | claude | complete | 5 | 4 | 5 | 0 | 0.0150 (4) | 20 | 144934/82348/None | True | - |
| tilelang/reverse_array/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0146 (4) | 20 | 154318/202481/None | True | - |
| tilelang/rmsnorm/fp16 | claude | complete | 5 | 4 | 5 | 0 | 0.0156 (1) | 20 | 161590/436333/None | False | - |
| tilelang/rope/fp16 | claude | complete | 5 | 3 | 5 | 0 | 0.0538 (4) | 20 | 154160/161638/None | True | - |
| tilelang/sigmoid/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0342 (5) | 20 | 159008/295193/None | True | - |
| tilelang/softmax/fp16 | claude | complete | 5 | 4 | 5 | 0 | 0.0163 (5) | 20 | 158854/370279/None | True | - |
| tilelang/streamk_matmul/fp16 | claude | complete | 5 | 3 | 5 | 0 | 1.5943 (2) | 20 | 183021/463069/None | True | - |
| tilelang/swiglu/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0820 (2) | 20 | 164210/320549/None | True | - |
| tilelang/top_k_selection/fp32 | claude | complete | 5 | 1 | 5 | 0 | 0.0391 (2) | 20 | 160544/482707/None | True | - |
| tilelang/vector_add/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0230 (3) | 20 | 148116/102122/None | True | - |
| tilelang/weight_dequant/fp16 | claude | complete | 5 | 5 | 5 | 0 | 0.0327 (5) | 20 | 157578/199207/None | True | - |
| tilelang/1d_conv/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.6467 (5) | 20 | 104351/83457/76411 | True | - |
| tilelang/2d_conv/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.1388 (4) | 20 | 108561/106260/97820 | True | - |
| tilelang/2d_max_pooling/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0460 (5) | 20 | 103476/75444/69558 | True | - |
| tilelang/3d_conv/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.9536 (5) | 20 | 118013/101223/86834 | True | - |
| tilelang/argmax/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.0192 (5) | 20 | 101396/37752/33315 | True | - |
| tilelang/batch_normalization/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0263 (3) | 20 | 111451/66846/55516 | True | - |
| tilelang/batched_matmul/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0215 (1) | 20 | 104741/77831/72628 | True | - |
| tilelang/bitonic_sort/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.9402 (5) | 20 | 115118/67634/52733 | True | - |
| tilelang/block_sparse_attention/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0681 (5) | 20 | 114880/67112/57493 | True | - |
| tilelang/cross_entropy/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0059 (3) | 20 | 100195/34286/28577 | True | - |
| tilelang/dequantize_rowwise/int8 | gpt | complete | 5 | 3 | 5 | 0 | 0.0067 (5) | 20 | 97046/39657/36653 | True | - |
| tilelang/destindex/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0425 (1) | 20 | 105083/45371/39765 | True | - |
| tilelang/dropout/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0236 (3) | 20 | 95715/22477/20337 | True | - |
| tilelang/flash_attention/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 10.9465 (5) | 20 | 104638/46083/39393 | True | r1:compliant, r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/flash_decode/fp32 | gpt | complete | 5 | 4 | 5 | 0 | 0.0059 (5) | 20 | 101765/51105/45889 | True | r1:compliant, r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/fused_activation/fp32 | gpt | complete | 5 | 3 | 5 | 0 | 0.0603 (4) | 20 | 96079/30034/26526 | True | - |
| tilelang/gaussian_blur/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0787 (5) | 20 | 102494/102381/91278 | True | - |
| tilelang/histogramming/int32 | gpt | complete | 5 | 5 | 5 | 0 | 0.0241 (4) | 20 | 103240/81115/72132 | True | - |
| tilelang/interleave/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0270 (5) | 20 | 96030/41798/37847 | True | - |
| tilelang/jacobi_stencil_2d/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.0334 (5) | 20 | 95909/60934/55289 | True | - |
| tilelang/kl_divergence/fp32 | gpt | complete | 5 | 2 | 5 | 0 | 0.0267 (4) | 20 | 96334/34033/30666 | True | - |
| tilelang/l2_norm/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.0151 (1) | 20 | 98992/38034/34344 | True | - |
| tilelang/layernorm/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.0177 (5) | 20 | 100530/47419/42974 | True | - |
| tilelang/leaky_relu/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.0321 (3) | 20 | 92916/27595/24812 | True | - |
| tilelang/linear_self_attention/fp32 | gpt | complete | 5 | 4 | 5 | 0 | 0.0293 (4) | 20 | 110978/76004/64464 | True | - |
| tilelang/matmul_fp32_fp16_fp8/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.8752 (1) | 20 | 100716/35863/32301 | True | r2:compliant, r5:compliant |
| tilelang/matmul_int8/int8 | gpt | complete | 5 | 5 | 5 | 0 | 0.2163 (5) | 20 | 100094/70529/64944 | True | r1:compliant, r2:compliant, r3:compliant, r4:compliant, r5:compliant |
| tilelang/matrix_copy/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0113 (4) | 20 | 95957/24471/22015 | True | - |
| tilelang/matrix_transpose/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0552 (5) | 20 | 101164/54789/49881 | True | - |
| tilelang/mean_reduction/fp16 | gpt | complete | 5 | 1 | 5 | 0 | 0.0184 (2) | 20 | 100369/28253/25153 | True | - |
| tilelang/moe_topk_gating/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0043 (5) | 20 | 102296/48806/42395 | True | - |
| tilelang/mul2/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0150 (5) | 20 | 96427/24293/22226 | True | - |
| tilelang/quantize_global/fp32 | gpt | complete | 5 | 2 | 5 | 0 | 0.0230 (3) | 20 | 95737/14581/12860 | True | - |
| tilelang/radix_sort/int32 | gpt | complete | 5 | 1 | 5 | 0 | 0.9469 (1) | 20 | 119780/81006/65223 | True | - |
| tilelang/relu/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0150 (4) | 20 | 95262/28352/26080 | True | - |
| tilelang/reverse_array/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0143 (4) | 20 | 96978/60765/56375 | True | - |
| tilelang/rmsnorm/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.0160 (5) | 20 | 101607/55161/51110 | True | - |
| tilelang/rope/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.0530 (2) | 20 | 100901/42013/38304 | True | - |
| tilelang/sigmoid/fp16 | gpt | complete | 5 | 2 | 5 | 0 | 0.0377 (3) | 20 | 96356/22651/20007 | True | - |
| tilelang/softmax/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 0.0163 (3) | 20 | 98862/52628/47856 | True | - |
| tilelang/streamk_matmul/fp16 | gpt | complete | 5 | 5 | 5 | 0 | 1.1120 (5) | 20 | 110884/55480/47665 | True | r3:compliant |
| tilelang/swiglu/fp16 | gpt | complete | 5 | 3 | 5 | 0 | 0.0850 (5) | 20 | 96827/27328/24378 | True | - |
| tilelang/top_k_selection/fp32 | gpt | complete | 5 | 3 | 5 | 0 | 0.0187 (4) | 20 | 106927/122312/108225 | True | - |
| tilelang/vector_add/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.0231 (3) | 20 | 94512/31558/29058 | True | - |
| tilelang/weight_dequant/fp16 | gpt | complete | 5 | 4 | 5 | 0 | 0.0324 (3) | 20 | 97626/40593/37267 | True | r4:compliant |
