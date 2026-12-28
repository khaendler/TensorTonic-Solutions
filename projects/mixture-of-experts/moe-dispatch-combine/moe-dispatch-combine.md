## Dispatch and combine

In a large model the experts live on different devices. Dispatch sends each token to the devices of its experts, and combine brings the results back, weighted by the gates. GShard and Switch Transformer write both steps as tensor operations so they can run in parallel across many accelerators.

## Why not run every expert on every token

That gives the right numbers but costs E times the compute of one expert, which removes the whole advantage of a sparse model. A mixture of experts is only cheap because each token visits k experts.