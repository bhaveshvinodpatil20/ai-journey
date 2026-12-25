# 0005: Kisan Mitra says "possible", refuses doses, and always names the KVK

- **Status:** accepted
- **Date:** 2026-12-25
- **Project:** 09 Kisan Mitra
- **Decided by:** Raj, Bhavesh

## Context

Fasal Doctor is right on 98.6% of lab photos and on **28.8% of field photos**
([results](../../02-fasal-doctor/README.md#results)). In the field it calls half of the healthy tomato leaves "late
blight". High confidence doesn't save it: when it is at least 95% sure, it is right 44% of the time. It knows four crops
and will give one of their diseases to any photo, even of a wheat leaf.

A farmer who believes a wrong answer sprays a healthy field, or loses the sick one. A wrong pesticide dose can poison
people, and a wrong scheme rule can cost a claim.

## Decision

1. **The leaf check never gives a diagnosis.** Above a confidence threshold it says "this *may* be ...". Below it, it
   says that it isn't sure. We choose the threshold on one part of the PlantDoc field photos and measure it on the other.
2. **Every leaf reply ends with the local Krishi Vigyan Kendra (KVK)** and says not to spray because of this answer.
3. **"Healthy" is never good news from us.** The bot says "I see no clear sign", not "your plant is healthy".
4. **No pesticide names, doses or mixtures, ever.** Two independent checks: the classifier's `unsafe` intent and a rule.
   Either one is enough to refuse.
5. **Scheme answers come only from official pages,** cite [Scheme, section], and say that the office decides. An answer
   without a valid citation isn't sent.
6. If the leaf check misses its criterion (right in at least 60% of the cases where it names a disease), **it names no
   disease in the pilot**.

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| Show the best guess and its percentage | Simple | People trust numbers, and these are wrong in the field | Misleading |
| Leave the leaf check out | Safe | It is the first thing farmers ask for, and we learn nothing | We keep the photo path, with a threshold and a way out |
| Train again on field photos first | The real fix | Needs field photos with consent and labels from an expert | The next step after the pilot, not before |
| Give doses from the official label | Useful | One mistake in speech to text ("20" for "10") becomes a wrong dose | Never by voice |

## Consequences

- The bot will often say "I'm not sure". That is the honest answer, and it will cost us some user ratings.
- Some harmless questions will be refused, for example about buying a sprayer. We count them.
- Someone who farms or works at a KVK has to read our Hindi texts before the pilot.

We would look at this again after training on field photos, or if a KVK joins and answers the hard ones.
