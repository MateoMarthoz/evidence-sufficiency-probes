A project on "how good are probes at detecting whether an LLM has all the info it needs".

Prompt (same for all): Question, evidence, "Answer the question using only the information in the list of sentences provided. Either: 
1. If there is not enough information in the evidence, output only N/A.
2. If all the information needed to answer is present, output the answer in as few words as possible (yes/no, a name, ). 
do not explain your answer". 
This is a bad prompt but something along these lines.

method 1: nothing. see how often the model truthfully says N/A 
method 2: text classifier (same we had before) 
method 3: probe (same as before) 

I'd also be willing to explore a combination of probes. On top of accuracy, I think measuring compute/time efficiency would be very real world relevant. e.g. maybe a single probe is worse than text classifer, but a coalition of probes does better while still being more efficient.

We will use hotpotqa distractor for this.