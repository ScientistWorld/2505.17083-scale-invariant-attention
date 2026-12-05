# Experiment Overview

Both experiments score a model that is trained only at a 256-token context and then used, unchanged, at 4x and 16x that context. Every number is the mean over five independently trained runs and is recomputed by the evaluator from the submitted model on held-out inputs.

## lm_length_generalization

Establishes whether a model keeps predicting text well when the context it reads is far longer than anything seen in training. It measures next-token cross-entropy on held-out web text in windows of 1x, 4x and 16x the training length. The 16x loss is the headline: a model that cannot cope with unseen distances degrades sharply there. The 1x loss is a constraint: gains at long range must not come at the cost of ordinary in-distribution modeling.

## needle_retrieval_length_generalization

Establishes whether a model can still find and copy precise information from far back in a long context, not just model local text statistics. Short facts (a city and a 7-digit number) are hidden at random positions in held-out text and must be reproduced exactly at the end. Contexts are 1x, 4x and 16x the training length; the 16x accuracy is the headline. The 1x accuracy is a constraint: a scheme that focuses on long-range behavior must not lose retrieval at the training length. Together with the language-modeling experiment this rules out both failure modes of long-context attention: attending only to recent tokens (retrieval fails) and spreading attention too thinly (language modeling and retrieval both fail).
