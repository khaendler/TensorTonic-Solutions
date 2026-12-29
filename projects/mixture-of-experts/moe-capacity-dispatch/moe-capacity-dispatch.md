## Why a fixed capacity

Accelerators need tensor shapes known in advance, so each expert gets a buffer of C slots. A capacity factor above 1 leaves head room for uneven routing; Switch Transformer found 1.0 to 1.25 worked well and reported fewer than 1 percent of tokens dropped once the load was balanced.

## What dropping costs

A dropped token skips that expert entirely and passes to the next layer only through the residual connection. If the router sends most tokens to one expert, most of them are dropped, which is why balancing the load matters.