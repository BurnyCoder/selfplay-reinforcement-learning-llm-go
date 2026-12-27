"""Limit simultaneous padded work. No reply is shortened, discarded or split between positions."""


def branch_length(codec,q):
    """Include the original question and the longer cue. Only the message terminator is removed."""
    return len(codec.ids(q["prompt"]))+len(q["tokens"])-1+max(map(len,codec.suffixes))


def batches(rows,work=4096,*,size=len):
    """Form adjacent groups of paired readouts. Long pairs run alone, at full length."""
    if work<=0:
        raise ValueError("Positive work estimate required")
    start = longest = 0
    for i,row in enumerate(rows):
        n = size(row)
        if i>start and 2*(i-start+1)*max(n,longest)>work:
            yield rows[start:i]
            start,longest = i,0
        longest = max(n,longest)
    if start<len(rows):
        yield rows[start:]


def checkpoint_training(model):
    """Recompute activations during backward, including for blocks with a frozen input.

    https://docs.pytorch.org/docs/2.16/checkpoint.html
    https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/modeling_utils.py#L3118-L3167
    """
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant":False})
