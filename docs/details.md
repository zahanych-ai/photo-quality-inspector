# Quality inspector for product photos: the details

The [README](../README.md) has the result in short. All paths here start in the main folder of the repository.

- [The final test](#the-final-test)
- [The comparison with Claude](#the-comparison-with-claude)
- [In and out](#in-and-out)
- [How it works](#how-it-works)
- [The data, and what it may give away](#the-data-and-what-it-may-give-away)
- [Cross-validation: how it was done](#cross-validation-how-it-was-done)
- [Cross-validation: results](#cross-validation-results)
- [The trials](#the-trials)
- [Speed and the ONNX file](#speed-and-the-onnx-file)
- [Check the numbers yourself](#check-the-numbers-yourself)
- [Train it again](#train-it-again)
- [What FROZEN.txt covers](#what-frozentxt-covers)

"Cross-validation" means here: the training photos are divided into five folds, five models are trained, each without one fold, and each model is judged only on the fold that it has not seen. It is not a use in a factory.

## The final test

One run on 2026-12-27 with the program as it stands in `FROZEN.txt`, by an AI agent (Claude) that had not built the program. The way of counting was fixed before.
The same agent looked at the missed and at the rejected parts, with the mark of the program in view; the words "plain to see" and "damaged" below are its judgement (`final-test/looked-at.csv`).

| Of 40 defective parts found | |
|---|---|
| 40 | pipe_fryum |
| 39 | fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3 |
| 38 | capsules, cashew, chewinggum, pcb4 |
| 37 | candle |

- **Six of the 12 missed parts are plain to see:** a board without its four pins, one with two small parts missing, one with a pin missing, one with a dark spot on the socket, two chipped macaroni.
- **Of 20 rejected "good" parts, looked at one by one, 10 look damaged and 4 carry lint or dirt.** No label was changed for this.
- **Boards turned by half:** 22 of 1,606 good ones rejected (1.4%), as they are 14 (0.9%). The difference can be chance (8 in 100), but some of the old weakness may be left.
- **Mark:** the strongest cell of the map touches the defect in 94% of the defective photos, with one cell of slack in 98%. The exact point in `predictions.csv`, the middle of that cell, lies on the defect in 58%. The mark is larger than the defect (overlap 0.27).

The 95% range for "found" is 94.4 to 97.8%, for "wrongly rejected" 0.4 to 0.9%. 5 more defective and 14 good parts went to a person.
All other numbers in this file, except in the next section, are from the cross-validation, on the training part of the data. The ResNet-50 was compared only there.

## The comparison with Claude

Would a general AI model do as well, without any training? "Claude" means here the model Claude Sonnet 5.6 (`claude-sonnet-5-6`), asked through the API. Everything is in `compare_claude/`. The rules, the limits and the list of photos were fixed before the final run; it was done once, on 2026-12-27. An AI agent (Claude) started it; a program does the counting.

### How it was done

- **What Claude got:** for each product 8 example photos, 4 good and 4 defective, drawn by seed from the training part, with the kind and the place of the damage in words and pixels. Then one photo to judge. The file name was not sent.
- **What it answered:** a score from 0 to 100 and a short reason. All 1,572 answers could be used.
- **The same photos for both:** 15 good and 15 defective ones of each product, drawn by seed from the final test (`final.csv`).
- **The same rule for both:** for each product, at most 1 of 100 good practice photos may be rejected. In the main table, the limits of both come from the same 100 good training photos of each product (`practice.csv`). For the inspector, these photos were scored by a model that had not seen them.
- **Why 100:** it is the smallest number with which the rule works as meant, because one photo may lie above the limit. With 80 none may, and the limit gets too high (`small_sample.py`).
- **One run, on 2026-12-27.** The way of counting and the limits (`limits.json`) were fixed before Claude saw a photo of the final test. The result of the inspector in the final test was already known then.

### Result

| | Trained inspector | Claude Sonnet 5.6, 8 example photos |
|---|---|---|
| Defective parts found | 168 of 180 (93.3%, range 88.7 to 96.1) | 170 of 180 (94.4%, range 90.1 to 97.0) |
| Good parts wrongly rejected | 5 of 180 (2.8%, range 1.2 to 6.3) | 5 of 180 (2.8%, range 1.2 to 6.3) |
| Defective parts found or shown to a person | 174 of 180 | 177 of 180 |
| Good parts shown to a person | 1 of 180 | 10 of 180 |
| Ranking of the photos, mean of the products (AUROC) | 0.997 | 0.996 |

161 defective parts were found by both, 7 only by the inspector, 9 only by Claude, 3 by neither. This difference can be chance (exact paired test, p = 0.8). Of the good parts, 1 was rejected by both, 4 only by the inspector and 4 only by Claude.
Claude found 1.1 points more. The 95% range, if the practice photos and the final photos were drawn anew, goes from 2.8 points less to 9.4 points more (this range leans a little towards Claude, its middle is 2.9; with the limits held fixed it goes from 3.3 less to 5.6 more); for the rejected parts from 2.8 points less to 4.4 points more. So the comparison shows no winner, and it does not prove that both are equal.

The inspector is delivered with limits from all its good training photos, 300 to 604 for each product. With these:

| | Trained inspector | Claude Sonnet 5.6, 8 example photos |
|---|---|---|
| Defective parts found | 172 of 180 (95.6%, range 91.5 to 97.7) | 170 of 180 (94.4%, range 90.1 to 97.0) |
| Good parts wrongly rejected | 5 of 180 (2.8%, range 1.2 to 6.3) | 5 of 180 (2.8%, range 1.2 to 6.3) |
| Defective parts found or shown to a person | 174 of 180 | 177 of 180 |
| Good parts shown to a person | 1 of 180 | 10 of 180 |
| Ranking of the photos, mean of the products (AUROC) | 0.997 | 0.996 |

Here 8 defective parts were found only by the inspector and 6 only by Claude (p = 0.79), 2 by neither.

For each product, with the limits of the main table:

| Product | Found: inspector | Found: Claude | Good rejected: inspector | Good rejected: Claude |
|---|---|---|---|---|
| candle | 12 of 15 | 14 of 15 | 0 of 15 | 0 of 15 |
| capsules | 13 of 15 | 12 of 15 | 0 of 15 | 0 of 15 |
| cashew | 14 of 15 | 13 of 15 | 1 of 15 | 0 of 15 |
| chewinggum | 14 of 15 | 14 of 15 | 1 of 15 | 0 of 15 |
| fryum | 14 of 15 | 14 of 15 | 0 of 15 | 0 of 15 |
| macaroni1 | 14 of 15 | 14 of 15 | 0 of 15 | 1 of 15 |
| macaroni2 | 14 of 15 | 14 of 15 | 0 of 15 | 0 of 15 |
| pcb1 | 14 of 15 | 15 of 15 | 2 of 15 | 1 of 15 |
| pcb2 | 14 of 15 | 15 of 15 | 0 of 15 | 0 of 15 |
| pcb3 | 15 of 15 | 15 of 15 | 1 of 15 | 2 of 15 |
| pcb4 | 15 of 15 | 15 of 15 | 0 of 15 | 0 of 15 |
| pipe_fryum | 15 of 15 | 15 of 15 | 0 of 15 | 1 of 15 |
| all | 168 of 180 | 170 of 180 | 5 of 180 | 5 of 180 |

With 15 photos of a kind, one part is 6.7 points: the products cannot be ranked by this table.

**Why the inspector rejects 2.8% here and 0.6% in the whole final test.** It rejected 24 good parts in the whole test, and 5 of them happen to be among these 180 photos. On average it would be about one; five or more come up in 4 of 1,000 draws. How often Claude would reject a good part in the whole test is not known.

### What Claude's reasons say

Read in the answers only, without looking at the photos again:

- **The two miss mostly different parts** (three are missed by both). Three of the parts that are plain to see and that the inspector, as delivered, passed as good are among the 360 photos: the board without its four pins and the two chipped macaroni. Claude rejected all three and named the damage ("All four header pins are missing below the board's bottom edge").
- **Claude often sees something and is still not sure.** For 9 of its 10 missed parts the reason names a mark, such as a scratch, a dent or a notch; 7 of the 10 go to a person. Whether it is the damage that the data means was not checked.
- **Its score needs a limit from good photos.** With a plain limit of 50 it would have rejected 112 of the 1,200 good practice photos (9.3%). The limits by the rule lie between 53.5 (fryum) and 96.5 (capsules).

### What each way costs

| | Trained inspector | Claude Sonnet 5.6 |
|---|---|---|
| Before the first photo | 60 defective photos of each product with the damage marked, 300 to 604 good ones, six trainings of 9 to 10 minutes on a graphics card | 8 example photos and 100 good photos of each product; USD 8.50 for all 12 products |
| For each photo | no fee; a computer of your own | USD 0.0074 (USD 2.68 for 360) |
| 10,000 photos | no fee | about USD 74 |
| Time for one photo | 44 ms with a graphics card, about 0.7 s without | half of the answers within 2.5 s, the slowest 5.9 s |
| Photos leave the house | no | yes |

- Prices of the API in December 2026. The work of people, the computer and the electricity are not counted, and neither are the trials before the final settings (all 30 trainings: 8.8 hours).
- The API keeps the examples for 5 minutes; until then they cost a twentieth of the normal price. If the photos of a product come less often, each one costs about USD 0.046 instead of 0.006.

### What favoured which side

For Claude:

- It saw the photos at full size, the inspector at 448 x 588.
- It got examples of the right product. The inspector has to recognise the product.
- It was told what the damage in the examples is, and where.
- VisA has been public since 2022. Claude may have learned from these photos or their labels; this cannot be checked from outside.

For the inspector:

- It learned from all 6,493 training photos, and its settings were chosen from eight trials. The instructions for Claude were written once and not tuned.
- Better instructions, more examples or a larger model could do better. Claude Opus 5.6, at twice the price, was not tried.

### Count it again

Without the API, photos or weights. `check/labels.csv` is made from the small split file, see [Check the numbers yourself](#check-the-numbers-yourself).

    python compare_claude/compare.py score compare_claude/answers/final check/labels.csv compare_claude/final.csv final-test/as-they-are/predictions.csv
    python compare_claude/compare.py limits compare_claude/answers/practice cross-validation/scores.csv compare_claude/practice.csv --file check/limits.json
    cmp check/limits.json compare_claude/limits.json     # no output: the limits are the same
    python compare_claude/small_sample.py                # what few practice photos do to the rule

`score` prints the tables above and writes `answers/final/result.json` again. A score counts as above the limit only if it is higher: one defective part (s01793, macaroni2) lies exactly on the limit and is not counted as found.
`answers/practice/` holds the 1,212 practice answers (100 good photos of each product, and one defective one from a first trial), `answers/final/` the 360 of the final run: photo, product, score, reason, tokens (`input`, `written` to and `read` from the store of examples, `output`), USD and seconds. The message numbers of the API were left out.

### Ask it again

This needs the photos (`scripts/visa_data.py`, both parts), `pip install -r compare_claude/requirements.txt`, and a gateway: a small program that holds the key for the API and stops at a cost limit. It is the folder `apigate` of another repository by the same author, `agent-reliability-test`; put that repository next to this one. In a first terminal, here as a mock, which answers something without looking and costs nothing:

    python ../agent-reliability-test/apigate/gate.py --mode mock --port 18791 --limit-usd 20 --ledger check/ledger.jsonl

In a second one:

    python compare_claude/compare.py forecast            # the cost beforehand
    python compare_claude/compare.py run compare_claude/pilot.csv ../public/visa/train check/practice --base-url http://127.0.0.1:18791 --limit-usd 15
    python compare_claude/compare.py forecast --measured check/practice
    python compare_claude/compare.py run compare_claude/practice.csv ../public/visa/train check/practice --base-url http://127.0.0.1:18791 --limit-usd 15
    python compare_claude/compare.py limits check/practice cross-validation/scores.csv compare_claude/practice.csv --file check/my-limits.json
    python compare_claude/compare.py run compare_claude/final.csv ../public/visa/test check/final --base-url http://127.0.0.1:18791 --limit-usd 5
    python compare_claude/compare.py score check/final check/labels.csv compare_claude/final.csv final-test/as-they-are/predictions.csv --limits check/my-limits.json

With `--mode live` and a key (see the README of `apigate`) the same commands ask the API. Our run cost USD 11.19.
A run can be stopped with Ctrl+C and started again; no photo with a usable answer is paid twice. Only a hard end (`kill -9`, a power cut) loses the answers under way, at most four; the ledger of the gateway has their cost. After an error that may have been billed, the run stops and counts the call at its highest price.
`final.csv` was drawn with `compare.py draw LABELS final.csv --good 15 --defective 15`, `practice.csv` and `pilot.csv` in the same way from the training part. `practice_small.csv` is a smaller sample that was not needed.

    python -m unittest discover -s compare_claude/tests  # 29 tests with a mock, about half a minute, no cost

Without the gateway or the package `anthropic`, the tests that ask are left out.

## In and out

| | Format |
|---|---|
| In | A folder of photos (JPG, PNG, BMP, WebP), one part or one tray for each photo |
| Out | `predictions.csv`: one line for each photo: product, score, limit, verdict (good, look, defective), place of the strongest point |
| Out | `maps/`: one small grey picture for each photo; white means "defect here" |
| Service | `POST /inspect` with one photo; the answer is the same as JSON, or the photo with the marks |

You do not have to say which product is on the photo. The model recognises it (in cross-validation wrong for 1 of 6,493 photos, without a change of the verdict) and takes the limit of that product.

## How it works

1. **A pretrained vision model.** DINOv2 (base size, with registers) has learned from a very large collection of photos what things look like. It cuts the photo into small squares and describes each one. It is free for commercial use (Apache 2.0).
2. **Training on real defects.** The last 6 of its 12 blocks are trained further, 1,200 steps with 16 photos each, on photos of 448 x 588 pixels. Two outputs are added: one score for the whole photo, and a map with two by two cells for each square. The map learns from masks in which a person has marked the defect.
3. **Few defects, many good parts.** Only 11% of the photos show a defect. So each training step gets a fixed share of defective photos, and all products come equally often.
4. **It must not matter which way round a part lies.** Training photos are turned, mirrored, shifted and lit a little differently each time. Circuit boards are turned by half every second time, but not mirrored: a mirrored board does not exist.
5. **One rule for the limit.** For each product: at most 1 of 100 good training photos may be rejected. Each of these photos was scored by a model that had not seen it, in the same way as later in use: from the stored weights, in full precision. A limit never lies below a fixed score (-3, a chance of 5%), because down there nearly all good photos lie close together.
6. **A person looks at the doubtful ones.** Below that limit lies a second one: at most 5 of 100 good photos are rejected or shown to a person (and never below -3.5).

## The data, and what it may give away

VisA by Amazon, licence CC BY 4.0, official split "2cls_highshot". For training, only its training part is used: 5,773 good and 720 defective photos, 60 defective ones for each product.
The final test runs on the test part (3,848 good, 480 defective). It was locked away before the first line of code was written.

What the data may give away, and what the program cannot do:

- The damage was made by hand, for the data. It does not come from a real production line.
- Training and test photos come from the same camera and the same 12 products. For a new product you need new photos and a new training.
- **Which way round a board lies was a hint in the data.** 56 of 60 defective pcb1 boards lie turned by half, but only 131 of 602 good ones. Our first model never saw turned boards in training and had learned this: with all board photos turned by half, it rejected 548 of 2,410 good boards (22.7%). The present model saw boards both ways round, and rejects 25 of 2,410 (1.0%). On the photos as they are it finds 697 defective parts, the first one found 703: 8 lost, 2 gained, which can be chance (11 in 100). Boards lying at other angles, such as a quarter turn, were not tried.
- **Good and defective parts were not photographed in the same light.** A simple model that sees each photo only as 8 x 6 blurred points (in 9 of 10 photos the defect is smaller than one point) already finds 289 of 720 defective parts and rejects 58 of 5,773 good ones. The inspector does not seem to use this: with the light of the other group it finds 697 of 720, as before, and of 720 good photos it rejects 9 instead of 7.
- **It may use other habits of the data.** With the defect painted over, 431 of 720 defective photos are still called defective; of 720 good photos painted at such a place, 310. Painting leaves traces, so this neither proves nor excludes it.
- For the board pcb4, 59 of 60 defective boards have the print "FC-75", but only 55 of 603 good ones. The inspector rejects 3 of these 55 (5.5%), and 2 of the other 548 (0.4%). By chance alone a difference like this is rare (6 in 1,000), so this type of board may still count a little as damage.
- A photo of something else also gets an answer. The program does not notice that it is none of the 12 products. A cut-off file or a picture of one colour goes to a person; a file that is damaged inside but complete in length does not.

## Cross-validation: how it was done

The training photos are divided into five folds (`folds.py`, seed 20261225), each with the same share of every product and of defects.
Near-identical photos stay in the same fold: 24 groups with 59 photos were found (no two files are the same). The data does not say when one part was photographed twice from different sides, so such pairs may still lie in different folds.
Five models are trained; each one is measured on the fold it has not seen. For each fold, the limits come from the other four.

These numbers may be a little too good, for three reasons:

- The settings were chosen on fold 0. Without it: 555 of 576 found (96.4%), 37 of 4,619 rejected (0.8%).
- The lowest limit (-3) was added while the five folds were already being measured. Without it 698 defective parts are found instead of 697, and 59 good ones rejected (1.0%) instead of 44.
- Turning the boards by half was added after a first model had been measured on all five folds. The rule for taking the new model was fixed before its training: at most 3% of the good boards rejected when turned by half, at least 95% of the defects found and at most 2% of the good parts rejected on the photos as they are. No other setting was tried.

The locked test decides.

## Cross-validation: results

`python scripts/cross_validation.py` prints these tables, from the scores in `cross-validation/`.

### Against the simple comparison

| | DINOv2, fine-tuned | ResNet-50, fine-tuned |
|---|---|---|
| Defective parts found | 697 of 720 (96.8%, range 95.3 to 97.9) | 660 of 720 (91.7%, range 89.4 to 93.5) |
| Good parts wrongly rejected | 44 of 5,773 (0.8%, range 0.6 to 1.0) | 57 of 5,773 (1.0%, range 0.8 to 1.3) |
| Without fold 0 | 96.4% found, 0.8% rejected | 92.0% found, 1.1% rejected |
| Defective parts found or shown to a person | 97.8% | 97.4% |
| Good parts shown to a person | 0.5% | 5.2% |
| Ranking of the photos, mean of the products (AUROC / AP) | 0.9957 / 0.9875 | 0.9948 / 0.9732 |
| Training for one model | 9 to 10 minutes | 4 to 7 minutes |

The first DINOv2 model, with the same settings but without turned boards, took 34 to 42 minutes. It was trained in the first run of the queue, when the graphics card became too hot and the queue was paused nine times (`queue/log.txt`). A ResNet-50 took 35 minutes in that run and 3 to 4 a day later. So the hot computer is the likely reason, but this was not measured. The pauses are not counted in these times.

Both saw the same photos at the same size for 1,200 steps, boards turned by half every second time. The comparison is not quite even: DINOv2 also learned from the masks, and its settings were chosen from eight trials; ResNet-50 had only one set of settings, the usual one, and no masks. No ready-made anomaly detector was compared.
Of the 720 defective parts, 50 were found only by DINOv2 and 13 only by ResNet-50.

### Which way round a part lies

Every photo judged twice, as it is and turned by half, with the same limits (`turned.py`):

| | First model, as they are | First model, turned | This model, as they are | This model, turned |
|---|---|---|---|---|
| Defective parts found | 703 of 720 (97.6%) | 694 of 720 (96.4%) | 697 of 720 (96.8%) | 698 of 720 (96.9%) |
| of them boards | 236 of 240 (98.3%) | 229 of 240 (95.4%) | 230 of 240 (95.8%) | 233 of 240 (97.1%) |
| Good parts rejected | 43 of 5,773 (0.7%) | 574 of 5,773 (9.9%) | 44 of 5,773 (0.8%) | 46 of 5,773 (0.8%) |
| pcb1 | 6 of 602 (1.0%) | 34 of 602 (5.6%) | 5 of 602 (0.8%) | 4 of 602 (0.7%) |
| pcb2 | 3 of 601 (0.5%) | 243 of 601 (40.4%) | 6 of 601 (1.0%) | 10 of 601 (1.7%) |
| pcb3 | 4 of 604 (0.7%) | 146 of 604 (24.2%) | 4 of 604 (0.7%) | 5 of 604 (0.8%) |
| pcb4 | 7 of 603 (1.2%) | 125 of 603 (20.7%) | 5 of 603 (0.8%) | 6 of 603 (1.0%) |
| the other eight products | 23 of 3,363 (0.7%) | 26 of 3,363 (0.8%) | 24 of 3,363 (0.7%) | 21 of 3,363 (0.6%) |

The first model has the same settings, without turned boards (`configs/dinov2.json`).

### The five folds one by one

| Fold | Defective parts found | Good parts rejected |
|---|---|---|
| 0 | 142 of 144 (98.6%) | 7 of 1154 (0.6%) |
| 1 | 137 of 144 (95.1%) | 10 of 1154 (0.9%) |
| 2 | 139 of 144 (96.5%) | 11 of 1155 (1.0%) |
| 3 | 137 of 144 (95.1%) | 5 of 1154 (0.4%) |
| 4 | 142 of 144 (98.6%) | 11 of 1156 (1.0%) |
| all without 0 | 555 of 576 (96.4%) | 37 of 4619 (0.8%) |

### For each product

| Product | Defective parts found | 95% range | Good parts rejected | 95% range | Found or shown to a person | Good parts shown |
|---|---|---|---|---|---|---|
| candle | 57 of 60 (95.0%) | 86.3 to 98.3 | 6 of 600 (1.0%) | 0.5 to 2.2 | 98.3% | 0.3% |
| capsules | 58 of 60 (96.7%) | 88.6 to 99.1 | 3 of 361 (0.8%) | 0.3 to 2.4 | 98.3% | 0.3% |
| cashew | 57 of 60 (95.0%) | 86.3 to 98.3 | 4 of 300 (1.3%) | 0.5 to 3.4 | 95.0% | 0.7% |
| chewinggum | 59 of 60 (98.3%) | 91.1 to 99.7 | 3 of 302 (1.0%) | 0.3 to 2.9 | 98.3% | 0.3% |
| fryum | 57 of 60 (95.0%) | 86.3 to 98.3 | 2 of 300 (0.7%) | 0.2 to 2.4 | 95.0% | 2.0% |
| macaroni1 | 60 of 60 (100.0%) | 94.0 to 100.0 | 1 of 600 (0.2%) | 0.0 to 0.9 | 100.0% | 0.2% |
| macaroni2 | 59 of 60 (98.3%) | 91.1 to 99.7 | 5 of 600 (0.8%) | 0.4 to 1.9 | 98.3% | 0.2% |
| pcb1 | 57 of 60 (95.0%) | 86.3 to 98.3 | 5 of 602 (0.8%) | 0.4 to 1.9 | 96.7% | 1.3% |
| pcb2 | 58 of 60 (96.7%) | 88.6 to 99.1 | 6 of 601 (1.0%) | 0.5 to 2.2 | 96.7% | 0.2% |
| pcb3 | 58 of 60 (96.7%) | 88.6 to 99.1 | 4 of 604 (0.7%) | 0.3 to 1.7 | 98.3% | 0.3% |
| pcb4 | 57 of 60 (95.0%) | 86.3 to 98.3 | 5 of 603 (0.8%) | 0.4 to 1.9 | 98.3% | 0.8% |
| pipe_fryum | 60 of 60 (100.0%) | 94.0 to 100.0 | 0 of 300 (0.0%) | 0.0 to 1.3 | 100.0% | 0.3% |
| all | 697 of 720 (96.8%) | 95.3 to 97.9 | 44 of 5773 (0.8%) | 0.6 to 1.0 | 97.8% | 0.5% |

With 60 defective photos for a product, one more or one fewer is 1.7 points: the products cannot be ranked by this table. For capsules, three good photos look almost like defective ones to the model; the limit there is therefore high, and a defect with a middling score goes to a person instead of being rejected.

**What it misses.** The 23 missed defects are spread over ten products. Ten are on circuit boards, seven of these a missing component. The others are small chips, scratches, holes and spots, damaged corners, two unusual candle wicks and two faulty capsules. Seven of the 23 go to a person.

**What the numbers mean in a factory.** If 2 of 100 parts are defective, about 7 of 10 rejected parts are truly defective.

### The map

In 95.0% of the defective photos the strongest point of the map lies on the defect that a person had marked; in 98.1% on it or right beside it. "Point" means one cell of the map, 1/64 of the height of the photo; "right beside" allows one cell more.
The marked area and the area in the map overlap by only 0.28 (1 would be the same area). Counted in whole cells, where a cell that the mask only touches is defect, it is 0.53. The map shows the place, not the outline: its area is usually about 4 times as large as the marked one, around small defects even more.
For 21 of the 23 missed defects the map is empty as well, and also for 6 of the 697 that were found.

| Product | Strongest point on the defect | On it or one cell beside it | Overlap | Overlap in cells |
|---|---|---|---|---|
| candle | 95.0% | 98.3% | 0.21 | 0.45 |
| capsules | 98.3% | 98.3% | 0.35 | 0.61 |
| cashew | 93.3% | 96.7% | 0.27 | 0.53 |
| chewinggum | 98.3% | 100.0% | 0.40 | 0.64 |
| fryum | 96.7% | 100.0% | 0.30 | 0.52 |
| macaroni1 | 96.7% | 100.0% | 0.15 | 0.49 |
| macaroni2 | 100.0% | 100.0% | 0.14 | 0.48 |
| pcb1 | 90.0% | 96.7% | 0.31 | 0.56 |
| pcb2 | 88.3% | 93.3% | 0.25 | 0.50 |
| pcb3 | 93.3% | 98.3% | 0.30 | 0.53 |
| pcb4 | 90.0% | 95.0% | 0.40 | 0.55 |
| pipe_fryum | 100.0% | 100.0% | 0.26 | 0.56 |
| mean | 95.0% | 98.1% | 0.28 | 0.53 |

Average precision of the cells: candle 0.75, capsules 0.93, cashew 0.93, chewinggum 0.93, fryum 0.96, macaroni1 0.82, macaroni2 0.82, pcb1 0.92, pcb2 0.78, pcb3 0.79, pcb4 0.79, pipe_fryum 0.96; mean 0.86. This one needs the maps themselves, so only `report.py` can work it out, after a training.

## The trials

All on fold 0, 500 steps each (`configs/`). One training each, so small differences mean nothing.

| Trial | AUROC / AP |
|---|---|
| All 12 blocks trained, photos of 672 x 896, mostly cut-outs (`try_all`) | 0.993 / 0.970 |
| The same with 448 x 588 (`try_low`) | 0.995 / 0.971 |
| As `try_all`, boards not mirrored (`try_upright`) | 0.992 / 0.973 |
| As `try_low`, whole photos only, boards not mirrored (`try_whole`) | 0.998 / 0.984 |
| As `try_whole`, with made-up damage on good boards (`try_made_up`) | 0.997 / 0.977 |
| **As `try_whole`, only the last 6 blocks trained (`try_last6`)** | **0.998 / 0.985** |
| As `try_whole`, small added layers trained instead (LoRA, `try_lora`) | 0.995 / 0.972 |
| As `try_whole`, DINOv2 not trained at all, only the outputs (`try_head`) | 0.947 / 0.802 |

`try_last6` was taken for the five folds, with 1,200 steps instead of 500: as good as training everything, with half the memory. The turned boards came later (`dinov2_turned`).

## Speed and the ONNX file

One photo, one after the other, reading and shrinking the file included (`compare_engines.py`):

| | Time for one photo |
|---|---|
| Graphics card (RTX 5080 laptop), PyTorch | 44 ms |
| Processor, 8 threads, PyTorch | about 0.6 s |
| Processor, 8 threads, ONNX Runtime | about 0.7 s |

The card was idle and at 65 to 68 degrees. The processor was also busy with other programs, so its two times are upper limits and do not rank PyTorch against ONNX Runtime.
On 120 photos, the ONNX file and PyTorch on the processor differ by at most 0.00001 in the score, ONNX and the card by at most 0.001. No verdict was different.

## Check the numbers yourself

### The cross-validation

    python scripts/cross_validation.py                   # no photos and no weights needed

It reads two files:

- `cross-validation/scores.csv`, one line for each of the 6,493 training photos: name, product, label and kind of defect from VisA, the fold; `lies` (for boards: the usual way or turned by half), `fc75` (for pcb4: has the print or not); the score of this model for the photo as it is (`inspector`) and turned by half (`inspector_half_turn`), the product that it saw; the same two scores of the first model, and the score of the ResNet-50.
- `cross-validation/maps.csv`, one line for each of the 720 defective photos: does the strongest cell touch the defect, does it or one beside it, the overlaps, and the share of the photo that a person and the map marked.

The names t00000 and so on are those of `folds.json`. Besides the tables, the program prints the single numbers of this file (lost and gained defects, FC-75, empty maps) and checks that the limits in `final/limits.json` come out of these scores.
Not in the two files: the numbers on light and painted defects (`hints.py`, needs a training and the photos), the average precision of the cells, and the trials (`queue/trainings.csv` has one line for each).

### The final test

`final-test/` holds what the program answered in the one run, `as-they-are/` for all 4,328 photos and `turned/` for the 1,766 boards turned by half: `predictions.csv` (one line for each photo), `run.json`, and the numbers in `score.txt` and `score.json`. `result.json` has all counts and ranges together, `looked-at.csv` what was seen on the missed and on 20 of the 24 rejected parts. `run.json` names the checksum of `FROZEN.txt`; `sha256sum FROZEN.txt` gives the same.

The labels come from the official split file, [2cls_highshot.csv](https://github.com/amazon-science/spot-diff/blob/main/split_csv/2cls_highshot.csv), a small file; the photos are not needed. The link opens a web page: save the raw file ("Download raw file"), not the page. Then:

    python scripts/visa_data.py 2cls_highshot.csv --part test --out check   # check/labels.csv
    cp -r final-test/as-they-are final-test/turned check/                   # score.py writes into the folder that it reads
    python score.py check/as-they-are check/labels.csv                      # 463 of 480 and 24 of 3,848
    grep -E "^id|,pcb" check/labels.csv > check/boards.csv
    python score.py check/turned check/boards.csv                           # 156 of 160 and 22 of 1,606

`LABELS.csv`, the second file for `score.py`, needs the columns id (or image), product and label, and for `--masks` also mask. `score.py` stops if a photo has no prediction or a prediction has no label. It reads the maps from the small grey pictures, which are a little coarser: the average precision of the cells comes out about 0.02 lower than above.

The maps of the test photos are not in the repository. For the numbers about the mark, or to repeat the whole test, take the archive (link in the next section):

    python scripts/visa_data.py VisA_20220922.tar --part test               # ../public/visa/test
    python predict.py ../public/visa/test/images OUT_FOLDER
    python score.py OUT_FOLDER ../public/visa/test/labels.csv --masks ../public/visa/test

## Train it again

This needs a graphics card (here one with 16 GB), the photos and the two pretrained models. The programs look for them next to this repository:

| What | Where from | Where to |
|---|---|---|
| VisA photos and masks | [VisA_20220922.tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) (1.9 GB), the address given by [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) | `python scripts/visa_data.py VisA_20220922.tar` makes `../public/visa/train/` (elsewhere: `--out FOLDER`, then `--data FOLDER` for the programs below) |
| DINOv2 base with registers | [facebook/dinov2-with-registers-base](https://huggingface.co/facebook/dinov2-with-registers-base): `config.json`, `model.safetensors` | `../models/dinov2-reg-base/` (or `--models FOLDER`) |
| ResNet-50, only for the comparison | [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) | `../models/resnet50/` |

`scripts/visa_data.py` gives the photos the names that `folds.json` uses (t00000 and so on), writes `train.csv` with label, kind of defect and mask for each, and compares everything with the data that this inspector learned from. So the five folds are the same as here. It was run on the real archive: the training part came out byte for byte the same, the test part got the same labels as ours. Small differences in the numbers remain possible: a graphics card does not add up in the same order every time.

    python train.py --config configs/NAME.json --fold 0  # 0 to 4, or all; saves after each epoch, goes on after a stop
    python rescore.py NAME                               # the same scores in full precision, as predict.py makes them
    python report.py NAME                                # all numbers for the five folds
    python turned.py NAME                                # every photo as it is and turned by half
    python hints.py NAME                                 # light, damage painted over ("what the data may give away")
    python finish.py NAME                                # final/: weights, limits, ONNX file
    python compare_engines.py                            # PyTorch against ONNX, time for one photo
    python freeze.py                                     # FROZEN.txt
    queue/run.sh                                         # all 30 trainings of queue/jobs.txt one after the other, about 9 hours without pauses
    python folds.py                                      # only for photos of your own: divides them into five folds, writes folds.json

NAME is a file in `configs/` without its ending; the present model is `dinov2_turned`. `finish.py` needs all five folds and `all`. For the ONNX file it switches off one step inside PyTorch 2.16 (a private function, not needed here); with another version of PyTorch this place may need a change.
`queue/run.sh` uses all processor cores; `CORES=8-23 queue/run.sh` only those. `queue/heat_guard.sh` pauses the trainings while the computer is too hot.
All 30 trainings together took 8.8 hours without and 12.8 hours with the pauses for cooling, on one laptop graphics card with 16 GB (RTX 5080).
`queue/log.txt` says when each of the 30 trainings ran (`python training_time.py` adds up the hours without the pauses), `queue/trainings.csv` what each one measured on the fold it had not seen. Those values are in half precision and over all products together, so they differ a little from the tables above. The MLflow record itself is made again in `mlruns/` by each training; it is not in the repository.

## What FROZEN.txt covers

`FROZEN.txt` holds the checksums of the programs in the main folder, `configs/`, `folds.json` and everything in `final/`. It was written before the final test, and nothing in this list has changed since. `predict.py` compares these files first and stops if one was changed or is new.
Not in the list, and partly written or changed after the test: `README.md`, `docs/`, `examples/`, `cross-validation/`, `compare_claude/`, `scripts/`, `tests/`, `queue/`, `final-test/`, `requirements.txt` and the licence files. `predict.py` reads none of them.
After a change of your own, or on Windows, where the paths in `FROZEN.txt` are written differently, use `python predict.py --not-frozen`. `predict.py` never looks for labels.
The service has no such check. It answers `POST /inspect` with JSON, or with the photo and its marks if the address ends in `?answer=picture`; `GET /health` says whether it is ready.
