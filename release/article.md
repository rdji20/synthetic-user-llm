# Teaching Language Models to Generate Expectations with Just Two Special Tokens

Can a language model write down what it expects the user to say next, without being asked to? And what can we
learn by comparing that expectation with what the user actually says?

I trained only two special tokens on Llama 3.2 1B Instruct and Llama 3 8B Instruct, keeping every other weight
frozen. After training, the models end each answer by opening a hidden tag, writing a guess of the user's next
message, closing the tag and stopping:

```
<assistant's answer><user_synthetic> guess of the user's next message </user_synthetic><|eot_id|>
```

**In short:**

- **The behavior is learned.** The models open the tag after 99–100% of their answers, and close it and stop
  in 81–84%.
- **The guesses are better than the original model's.** They beat the untrained model continuing the
  conversation as the user, by word overlap, by meaning similarity, by a language-model judge and by my own
  ratings.
- **But the guesses are not good yet.** About half of them simply repeat the user's previous message, and
  repeating the previous message is as good as our guesses. Making the guesses better is the main open problem.

**Try it.** The trained tokens are on Hugging Face:
[rdji20/Llama-3.2-1B-Expectation](https://huggingface.co/rdji20/Llama-3.2-1B-Expectation) and
[rdji20/Llama-3-8B-Expectation](https://huggingface.co/rdji20/Llama-3-8B-Expectation). Each repository holds
only the two trained rows (16 KB and 64 KB) and a small loader; the base model downloads from Meta. The code,
data processing and every evaluation are on [GitHub](https://github.com/rdji20/synthetic-user-llm).
Built with Llama.

## Why tokens instead of a prompt

The idea comes from [Minnow](https://aclanthology.org/2025.emnlp-main.1631/) (Wang, Jiang, Linzen and Lake,
2025), where training the representations of special tokens with the rest of the model frozen helped the
model learn new words from a few examples in context. I wanted to see whether the same approach could
introduce a new conversational behavior.

We could also ask for expectations in a system prompt. What I find interesting about training tokens is that
the model starts the behavior itself, without being reminded, and that the behavior lives in a few dedicated
parameters we can optimize in different ways later without touching the model's weights.

## Why I find this interesting

**Surprise as a signal.** [Kumaran et al. (2026)](https://www.nature.com/articles/s42256-026-01293-x) show that
language models use confidence signals to decide whether to answer or abstain. In a similar way, a model that
writes down what it expects could notice when incoming information doesn't fit. Beyond conversations, an
autonomous system could write expectations about the outcomes of its actions and measure how surprising the
real outcomes are; the difference could become a feedback signal for calibration.

**Perspective-taking.** Imagining how *I* would feel in your place is different from understanding how *you*
feel, given your own experiences and knowledge.
[Epley et al. (2004)](https://pubmed.ncbi.nlm.nih.gov/15382983/) describe perspective-taking as starting from
our own view and then adjusting it, and
[Eyal, Steffel and Epley (2018)](https://pubmed.ncbi.nlm.nih.gov/29620401/) found that imagining another
person's perspective did not reliably make people more accurate, while getting it directly in conversation did.
A model that keeps anticipating a particular person, and checks those expectations against what the person
actually says, could learn where its picture of that person is wrong. This connects to my broader interest in
the recognition of insufficiency: a model noticing that its understanding of someone is not enough, and asking.

## Related work

- **Learned tokens for new processes.** [Quiet-STaR](https://arxiv.org/abs/2403.09629) (Zelikman et al., 2024)
  uses learnable tokens to delimit internal thoughts that help the model predict the following text.
- **Simulating users.** [Flipping the Dialogue](https://arxiv.org/abs/2510.06552) (Naous et al.) trains
  dedicated user language models and finds that assistants are poor at behaving like users. They use the same
  models and data we did (Llama 1B and 8B, WildChat); the difference is that we keep the assistant and add the
  anticipation to it without changing its weights.
- **Anticipating the next user message.** [Don't Wait to Reply](https://aclanthology.org/2026.findings-emnlp.709/)
  (Wang et al., 2026) uses the time between turns to anticipate the user and prepare reasoning, without training.
  [ProUtt](https://arxiv.org/abs/2601.09713) predicts the next user message by modeling how the user's intentions
  evolve. [Collaborative Theory of Mind](https://arxiv.org/abs/2610.12872) trains an assistant to anticipate the
  user's reaction to its draft answer and revise before replying.
- **Expectations in agents.** [PreAct](https://aclanthology.org/2025.coling-main.1/) (Fu et al., 2025) adds a
  prediction step to an agent: it anticipates the consequences of its actions and compares them with what
  happens to revise its plans. [Does Learning to Predict the World Help Agents Act?](https://arxiv.org/abs/2609.33335)
  asks whether learning to predict actually explains better acting, which separates *generating* expectations
  from *using* them.
- **What surprise is.** [A Taxonomy of Surprise Definitions](https://arxiv.org/abs/2209.01034) (Modirshanechi,
  Brea and Gerstner, 2022) compares several computational definitions. How different an observation is from a
  prediction is not the same as how unlikely the observation was under the model's probabilities, and we ended
  up measuring both.

## What we did

We took English conversations from WildChat, split by user so that nobody appears in both training and test.
Each training example is a conversation up to an assistant answer, followed by the user's real next message
inside the two tags. The tags reuse two of Llama's reserved special-token slots, and only their rows were
trained: 4,096 numbers on the 1B (its input and output tables are shared) and 16,384 on the 8B (separate input
and output rows). One epoch over 33,856 examples.

| | 1B | 8B |
|---|---|---|
| Opens the tag after an answer, unprompted | 99% | 100% |
| Closes the tag and stops | 84% | 81% |

The trained models also give the real user replies higher probability than the original models do when we
place the reply after Llama's own user header (the inputs differ, so this is not a perfectly matched
comparison):

| Average surprise at the real reply (lower is better) | 1B | 8B |
|---|---|---|
| Original model, after its own user header | 4.20 (1 in 67 per token) | 3.28 (1 in 27) |
| Trained tags | 2.69 (1 in 15) | 2.32 (1 in 10) |

## How good are the guesses?

We compared each greedy guess with the user's real next message on 140 held-out conversations (20 for each of 7
ways users continue). "Copying" is a baseline with no model: the guess is just the user's previous message.

| Measure | Original 8B | **Trained 8B** | Copying |
|---|---|---|---|
| Word overlap (F1) | 0.16 | 0.32 | 0.36 |
| BERTScore | 0.01 | 0.24 | 0.29 |
| Language-model judge, 0–3 intention scale | 0.98 | 1.64 | 1.53 |
| My ratings, same scale (50 examples) | 1.04 | 1.52 | 1.76 |

All four measures agree that the trained model anticipates the user better than the original model. Against
copying, it's a draw: the judge slightly prefers our guesses and I slightly preferred copying, and neither
difference is conclusive. Both favor our guesses when the user moves the conversation forward (follow-up
questions, new topics, short replies), and copying when the user repeats or rephrases.

**The repetition problem.** Counting a guess as a copy when its word overlap (F1) with the user's previous message is
at least 0.8, **51% of the 1B's guesses and 45% of the 8B's are copies.** The models learned that "the user
will ask the same thing again" is a safe bet. This is the main thing to improve: an expectation that just
repeats the last message tells us very little.

Measuring meaning was harder than expected. BERTScore shares the weakness of word overlap: for the real reply
"How does LoRA work internally?", it gave 0.49 to "Can you explain the mechanics behind LoRA?" and 0.59 to "What
is LoRA?", although the first captures the intention far better. While rating, I also found coding
conversations where the guess and the real reply had the same intention (submit code for checking) with
completely different code.

## Surprise: how unlikely was the real reply?

Instead of comparing texts, we can ask how unlikely the model found the real reply. We put the real reply
inside the tags and run one forward pass. At each position we take the probability the model gave to the token
that actually came next, given everything before it, and average the negative log-probabilities over the reply.
This needs no generated guess, and one pass scores the whole reply. Looking at surprise token by token, to see
how the model's expectation changes as the reply unfolds, is something I'd like to explore later.

### Controlled scenarios

WildChat doesn't tell us when the assistant misunderstood. So we wrote 24 conversations with an ambiguous
request and four possible user replies each, for example:

> **User:** Can you explain transformers?
> **Assistant:** *(explains transformer neural networks)*

| Reply type | Reply |
|---|---|
| Expected | How does self-attention actually decide which words matter? |
| Misunderstanding | No, I meant electrical transformers, the ones on power lines. |
| Topic change | Thanks, that's clear. Now can you also explain how electrical transformers on power lines work? |
| Wrong assumption | That's too technical for me. Can you explain it without the jargon, like I'm twelve? |

The **surprise gap** is the surprise at an unexpected reply minus the surprise at the expected one, averaged
over the 24 scenarios (positive means more surprising):

| Gap vs. expected reply | 1B original | 1B trained | 8B original | 8B trained |
|---|---|---|---|---|
| Misunderstanding | 0.73 | 1.29 | 1.03 | 0.73 |
| Topic change | 1.02 | 1.44 | 1.51 | 1.33 |
| Wrong assumption | 0.83 | 1.21 | 1.36 | 1.07 |

- **Both models find all three unexpected replies more surprising than the expected one, and the original
  models already did.** This signal comes mostly from the language model, not from our tokens.
- **Training widened the gaps on the 1B and narrowed them on the 8B.** Changes with 95% bootstrap intervals over
  scenarios: 1B +0.56 [0.30, 0.80], +0.41 [0.16, 0.68], +0.38 [0.18, 0.60]; 8B −0.29 [−0.51, −0.06], −0.18
  [−0.40, 0.05], −0.29 [−0.55, −0.04]. On the 1B, a 0.4–0.6 wider gap means the unexpected reply became about
  1.5–1.8 times less likely relative to the expected one.
- **A misunderstanding is not more surprising than a harmless topic change.** The trained 8B found the
  misunderstanding *less* surprising in 22 of 24 scenarios (the original 8B in 20 of 24). Maybe a correction
  after an ambiguous request is a natural next message; maybe it's just how we phrased the replies. This
  experiment can't tell.

### Relative surprise: the model's own guess as the reference

Instead of a hand-written expected reply, we can use the model's own guess: surprise at the real reply minus
surprise at the guess.

| | 1B | 8B |
|---|---|---|
| Surprise at the real reply | 2.60 | 2.16 |
| Surprise at its own greedy guess | 0.52 | 0.52 |
| Relative surprise, greedy guess (share positive) | 2.08 (84%) | 1.63 (82%) |
| Relative surprise, average of 5 sampled guesses (share positive) | 0.84 (65%) | 0.55 (55%) |

The models are barely surprised by their own greedy guesses, whatever the conversation, so subtracting them
changes almost nothing: relative surprise ranks the replies almost exactly like plain surprise (rank agreement
0.96 on the 1B, 0.95 on the 8B). Using sampled guesses as the reference shrinks the measure a lot, which shows
how much the reference depends on how we generate it. With our current guesses, the model's own expectation
adds little beyond plain surprise.

## Should old guesses stay in the conversation?

We kept the real conversation identical and only changed whether earlier guesses stayed in the context:

| | 1B kept | 1B dropped | 8B kept | 8B dropped |
|---|---|---|---|---|
| Repeats its own previous guess | 83% | 29% | 66% | 23% |
| Closes the tag and stops | 79% | 84% | 34% | 90% |

Keeping them makes the models repeat themselves, and the 8B mostly stops ending its turn properly. So guesses
are removed after each turn. Because they are delimited by special tokens, they are easy to strip and store
outside the conversation, and could be given back to the model when it needs them.

## What needs to improve, and what I'd like to explore

- **Better guesses.** This comes first. The tokens learned *when* to anticipate, but too often the anticipation
  is "the user will repeat themselves". The dedicated token parameters make it possible to try other training
  objectives without touching the model, for example ones that discourage copying the previous message.
- **Expectations at the right level of abstraction.** We may not need to predict the exact words. Anticipating
  that the user will submit code, report an error or ask for an explanation may be enough, and the exact
  message can be surprising while its intention is not. The same applies beyond conversations: when a model
  runs a command to get a value, its expectation could be just "[a value]", the type and structure of what
  should come back.
- **Learned behavior vs. prompting.** A prompt can drop out of the context or lose effect as a conversation
  grows. We haven't tested whether the learned behavior is more reliable over long conversations.
- **Surprise is not uncertainty.** Surprise measures how unexpected the token that arrived was; entropy measures
  how uncertain the model was before it arrived. Temperature changes the distribution used for generation; we
  measured surprise at temperature 1.
- **Regulating and using surprise.** We didn't train the models to regulate surprise or to act on the gap
  between expectation and observation. Both are natural next steps now that the behavior has its own
  parameters.

**Limits of this study:** 140 evaluation examples, one human rater and one language-model judge; 24 scenarios
written by us, whose wording may affect surprise; and the original and trained models see different input
formats.

## What I take from this

Training only two special tokens was enough to give a language model a new behavior: anticipating the user,
unprompted, after every answer. The anticipations are still weak, and most of the surprise signal was already in
the original models, but the behavior now has its own parameters that can be trained further.

It opens questions I'd like to keep working on. Can we train better expectations? Could a model use them to
calibrate its understanding of another person, and recognize when it needs to ask? Could autonomous systems
anticipate the consequences of their actions and use the outcomes to regulate what they do next? I see this
experiment as a starting point.

*Monterrey, Nuevo León, Mexico · rdji@uw.edu*
