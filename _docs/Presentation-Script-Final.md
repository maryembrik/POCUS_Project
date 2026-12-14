# POCUS-Emergency — Full presentation script

For the 23-slide deck. Audience: emergency physicians, with technical academics in the room.
Roughly **16–18 minutes** spoken at an unhurried pace.

**The spine of the talk is a patient, not a pipeline.** A 71-year-old woman with acute
breathlessness is introduced on slide 3 and returns at every module. Every technical slide
answers one question out loud: *what does this do for her?* That is what keeps a jury of
clinicians with you through the modelling section, and it is what makes the limitations land
as honesty rather than as apology.

Three rules for delivery:

- **Never say the system "found" or "diagnosed".** It detects, reports, suggests. She is
  diagnosed by the physician.
- **Slow down on every limitation.** Do not rush them. They are the strongest material you
  have, and a jury that sees you volunteer them stops looking for what you are hiding.
- **Say the numbers once, clearly, then say what they mean.** Never read a table aloud.

---

## 1 · Title  (0:00 – 0:40)

> "Good morning. My project is called POCUS-Emergency.
>
> It is a multimodal assistant for emergency point-of-care ultrasound — and I want to be
> precise about that word *assistant*, because it is the entire design.
>
> This system does not diagnose. It assembles what is known about a patient, reads the scan,
> says plainly what it is not sure about and what it has not seen — and then it stops, and the
> physician decides.
>
> Four perception models, a reasoning layer, and a safety layer that runs before any of them
> is trusted. Let me show you why it is built that way."

---

## 2 · From clinical problem to deployed system  (0:40 – 1:20)

> "The work follows CRISP-DM, and so does this presentation — business understanding, data,
> preparation, modelling, evaluation, deployment.
>
> I mention the method for one reason. Two of these phases are the ones most projects skip:
> **data understanding** and **evaluation**. In this project they are where the most important
> results came from — including the moment I had to throw away a number I liked.
>
> So we will walk the phases in order, and the story ends with software that runs."

---

## 3 · The problem — meet the patient  (1:20 – 2:30)

> "Let me start where you start.
>
> It is the middle of the night. A 71-year-old woman arrives, acutely breathless. Her heart
> rate is 122, her blood pressure 88 over 62, her saturation 88 per cent. She is febrile.
>
> You have minutes. And the information about her does not arrive together: her observations
> come from the nurse, her bloods come back over the next hour, and the ultrasound is in your
> own hands at the bedside.
>
> POCUS gives you real information immediately — but what it tells you depends on who is
> holding the probe. And while you integrate all of it, under time pressure, you also have to
> keep track of what you have *not* got yet.
>
> **That last part is where error enters.** Not in reading the scan. In forgetting what is
> still missing while you read it."

*(pause, then the green line)*

> "So the objective is not to replace your judgement. It is to hold all of this in one place,
> and to be honest about the gaps. You decide."

---

## 4 · The proposed solution  (2:30 – 3:15)

> "Four things, and each one exists because of that patient.
>
> **Centralised evidence** — her observations, her bloods and her scan on one screen, so you
> are not assembling them in your head.
>
> **Explicit uncertainty** — every finding carries how reliable it is, and anything not
> measured is labelled *not measured*, never left blank. A blank cell gets read as normal. Those
> are not the same thing, and at 2 a.m. the difference matters.
>
> **Structured reasoning** — the assessment is built from listed evidence, so every sentence
> traces to something a model actually produced.
>
> **A record that persists** — her examination is still there tomorrow, with the images.
>
> And it is delivered as working software, not a notebook."

---

## 5 · What already exists  (3:15 – 4:10)

> "I should be clear about what is new here, because there is related work.
>
> The closest is **Auto-US**, published this year — the first agent to combine deep learning
> with language models for ultrasound diagnosis. Three organs, like mine. Structurally very
> similar.
>
> Three differences, and they are the contribution.
>
> Auto-US pairs the scan with clinical **text**. Mine pairs it with **structured
> measurements** — her actual heart rate, her actual lactate — so the system can reason about
> values and about thresholds.
>
> Auto-US reports no confidence calibration, no representation of missing data, and no policy
> for what to do when two sources disagree. Those three mechanisms are exactly what this
> project treats as central."

*(if asked about their accuracy — and someone may be)*

> "They report 86.7 per cent on their own benchmark. That is a different task on a different
> dataset, and the two numbers are not comparable. This table compares **capabilities**, not
> performance — deliberately. My claim is not that my models are more accurate than published
> ones. It is that they are assembled into a system that knows what it does not know."

---

## 6 · Objectives  (4:10 – 4:45)

> "On the clinical side: reduce time to a decision, reduce error for less experienced
> operators, make uncertainty visible, and keep the clinician in charge.
>
> Note the first one says **not demonstrated**. I have not run a study measuring time to
> diagnosis, so I will not claim it.
>
> On the data-science side, each of those becomes something buildable: calibrated confidence,
> an explainability layer, a structured state that records what was *not* measured, a reasoning
> layer that stays grounded, and an escalation policy.
>
> One principle underneath all of it — **AI assists the reasoning. It does not replace the
> judgement.**"

---

## 7 · The architecture  (4:45 – 5:45)

> "Here is the whole system on one slide.
>
> Our patient enters at the left. Two branches run in parallel, because they have no dependency
> on each other: a **triage agent** reading her observations, and **ultrasound agents** — lung,
> heart, gallbladder — reading whatever was scanned.
>
> Both feed one **clinical evidence** object. That is the important box. Every model writes
> into a single structured record, in the same shape, with the same rules.
>
> Then the reasoning agent works from that record. Then the safety layer checks it. Then it
> reaches you.
>
> Two things worth saying out loud.
>
> **The models produce evidence, not diagnoses.** No module on this slide emits a conclusion.
> They each contribute a piece, and the assessment is assembled from the pieces.
>
> And **the escalation and the alerts are computed before the language model runs.** Which
> means if the language model fails, or is slow, or is not loaded at all — and in this
> deployment it is not — the alerts on her case are still correct."

---

## 8 · Data understanding  (5:45 – 6:25)

> "Four independent public sources.
>
> For triage, pooled emergency-department registries — sixteen thousand encounters held out for
> testing. For lung, 187 clips from 165 patients. For the heart, CAMUS plus an independent
> external collection. For the gallbladder, a teaching atlas of 199 cases.
>
> They were not chosen for size. They were chosen against three conditions: that I could
> recover **which patient each file belonged to**, that the licence permitted research use, and
> that the images resembled point-of-care practice rather than a radiology suite.
>
> The first condition turned out to matter more than anything else, and the next slide is why."

---

## 9 · Data preparation  (6:25 – 7:00)

> "Raw data cannot be used directly, and how it is prepared decides what the results mean.
>
> Quality control, label inspection, case grouping, then the split, then modality-specific
> preprocessing.
>
> The highlighted step is the split — and it is governed by one rule that everything else in
> this presentation depends on."

---

## 10 · Why the split is by case  (7:00 – 8:00)

**Slow down. This slide is your credibility.**

> "Look at the gallbladder set. Ten thousand six hundred and ninety-four images — from **220
> patients**. Roughly 48 images of the same person.
>
> If I split those files at random, the same patient appears in training and in testing. The
> model recognises the patient. The score goes up. And nothing whatsoever has been learned
> about a patient it has never seen.
>
> So every split in this project is made **by case, never by image**. Clips from one patient
> never cross folds.
>
> I want to be direct about what that costs. It makes every number in this presentation
> **lower** than it would otherwise be. If you are wondering later why the accuracies are
> modest — this is the reason. The honest split costs accuracy and buys meaning, and for a
> system that would sit beside a clinical decision, that is the right trade."

---

## 11 · Triage  (8:00 – 9:00)

> "Back to our patient. The triage model reads what you have entered at the bedside — age, sex,
> heart rate, blood pressure, respiratory rate, saturation, temperature, pain, how she arrived.
> Ten entered values; eleven more derived from them, like shock index.
>
> Sixty-three per cent accuracy. High-urgency recall of 77 per cent. And the number I care
> about most: a **dangerous-miss rate of 1.36 per cent** — a genuinely high-acuity patient
> graded low.
>
> Now the part I would like you to take away.
>
> I have **two** triage models. A reference model that also sees hospital registration fields
> reaches 68 per cent. The deployed one — the one that actually runs — uses only what a
> clinician types at the bedside, and reaches 63.
>
> It is less accurate. And its dangerous-miss rate is **lower**: 1.36 against 1.55.
>
> On the error that actually matters, the deployable model is the better one. That is why the
> weaker model is the one in the product."

---

## 12 · Triage — the behavioural check  (9:00 – 9:45)

> "Accuracy on sixteen thousand records tells you about a population. It does not tell you
> whether the model moves the way a clinician would expect.
>
> So I wrote five patients by hand, across the acuity spectrum, and asked it to grade them.
>
> Three it recovers. The healthy young adult with a sprained ankle — low. The elderly patient,
> tachycardic, hypotensive, hypoxic, arriving by ambulance — high, at 83 per cent confidence,
> and it is the only one of the five it is confident about.
>
> Two it gets wrong, and they are not equivalent.
>
> The febrile young adult is graded **up** — over-triaged, at 38 per cent confidence. That is
> the harmless direction, and without conviction.
>
> The elderly patient with severe chest pain is graded **down**. That is the one that matters,
> and it is exactly the error the dangerous-miss rate on the previous slide is measuring.
>
> Five constructed cases prove nothing statistically. I am not offering them as evidence. I am
> offering them as a check that the model behaves the way you would — which no aggregate
> accuracy can show you."

---

## 13 · Lung — results  (9:45 – 10:40)

> "Her scan. Four findings: B-lines, consolidation, pleural effusion, pleural thickening.
>
> Macro AUROC 0.788. B-lines and consolidation around 0.83, with a sensitivity of 84 per cent
> on B-lines.
>
> Pleural effusion is the weakest at 0.718 — and I will tell you why before you ask. There are
> **24 positive cases** in the whole dataset. That number is the limitation, not the
> architecture.
>
> And one line I want to state as plainly as I can."

*(stop. say this slowly.)*

> "**Pneumothorax is not modelled by this system. It therefore cannot be excluded by it.**
>
> It is a motion sign — lung sliding — and it is invisible in a single still frame, so no
> amount of data would fix it here. The system reports it as **not assessed**. It never reports
> it as negative, and it never will.
>
> If you take one sentence from this presentation into a clinical setting, I would like it to
> be that one."

---

## 14 · Lung — what the model attends to  (10:40 – 11:20)

> "This is Grad-CAM — where the network was looking when it decided.
>
> One thing about how I chose these images. These are cases the model got **wrong**.
>
> That is deliberate. If I showed you four correct predictions, you would look at the heat maps
> and see them pointing at the pathology — because you already know where the pathology is.
> Attention maps of correct answers are not evidence; they are a Rorschach test.
>
> Showing failures lets you compare attention on a right answer against attention on a wrong
> one. That comparison is the only one from which anything follows without expert annotation of
> every image."

---

## 15 · Cardiac — results  (11:20 – 12:15)

> "The cardiac module segments the left ventricle and derives an ejection-fraction band from
> it.
>
> In-domain, the segmentation is strong — Dice of 0.928, essentially at the published nnU-Net
> benchmark.
>
> On an independent external collection it falls to **0.534**.
>
> I am showing you that number rather than the good one, because the honest headline for this
> module is the band a clinician would act on, not the segmentation underneath it: 63 per cent
> balanced accuracy against a 33 per cent chance level.
>
> Two things I want to be precise about.
>
> The ejection fraction here is a **geometric estimate** derived from area. It is a proxy. It
> is not a formal echocardiographic measurement and it does not replace one.
>
> And its mean error is 6.9 points — which volume correction halved, from 12.2. But 6.9 points
> is still enough to move a patient across a band boundary. So where an estimate falls within
> that margin of a cutoff, **the system says the value could lie on either side**. That margin
> is the module's own measured error. I did not choose a round number."

---

## 16 · Cardiac — where it fails  (12:15 – 12:50)

> "And because it is easy to name a generalisation gap and never show it — here it is.
>
> Five frames from the external set. The image, the reference contour, and what the model
> produced.
>
> Look at the shape of the failure. The prediction is **consistently smaller** than the truth,
> and it loses the apex. Every one of them. This is not noise — the model finds the ventricle
> and under-segments it.
>
> That matters clinically, because under-segmenting the ventricle biases the ejection fraction
> derived from it in a predictable direction. Which is precisely why the band, and not the
> Dice, is what this module reports."

---

## 17 · Gallbladder  (12:50 – 13:30)

> "Five reported groups, 199 cases. Balanced accuracy of 59.7 per cent against a 20 per cent
> chance level, and a calibration error of 0.024 — so when it says 0.8, it means something
> close to 0.8.
>
> Now the limitation, and for this audience it is more important than the accuracy."

*(slow)*

> "**This model was trained on a pathology teaching atlas. There is no healthy class in it.**
>
> It can tell you which abnormality is most consistent with the image. It **cannot** tell you
> that a gallbladder is normal — and the absence of a positive finding from it is not evidence
> of a normal gallbladder. The interface states that beside every result it produces.
>
> The outputs are ranked evidence, not independent probabilities of disease."

---

## 18 · The clinical reasoning agent  (13:30 – 14:20)

> "So: triage evidence, ultrasound evidence, and her clinical context all arrive here.
>
> And before this layer interprets anything, it establishes five things.
>
> Are important findings missing? Do the assessments agree with one another? Is there enough
> evidence to support a conclusion at all? What are the declared limits of what was measured?
> And is further assessment needed before deciding?
>
> Only then does it produce anything.
>
> What you receive is four things: a possible interpretation, the alerts and the limitations,
> **what evidence is missing**, and what would clarify the case.
>
> And one guarantee underneath it — every piece of evidence is enumerated and cited by
> identifier. Which means the reasoning layer physically cannot assert a finding that no module
> produced. Not 'is instructed not to'. **Cannot.** There is nothing for it to cite."

---

## 19 · Safety  (14:20 – 15:10)

> "This is the slide I would defend hardest.
>
> Safety here is not a disclaimer at the bottom of a screen. It is a layer in the architecture,
> and it runs **before** the language model, not after.
>
> Missing evidence, disagreement between sources, severity, uncertainty — all computed
> deterministically, from the structured record. The language model then explains. And its
> explanation is validated against the record before you ever see it.
>
> On the right are the four states any finding can occupy. **Detected.** **Unreliable** —
> detected, but on weak evidence. **Screened and not detected** — we looked, and did not find
> it. And **not assessed** — no model covers this.
>
> Those last two are different, and conflating them is how an AI system tells a clinician that
> something is absent when in truth nobody looked.
>
> So: absence of evidence is never recorded as evidence of absence. And that is enforced by the
> data structure — not by a convention that somebody has to remember."

---

## 20 · Global validation  (15:10 – 15:55)

> "How do you validate something like this? Model metrics are not enough, because most of what
> I have described is not a model.
>
> 339 automated tests. 150 regression checks over ten complete cases. Six automated checks
> covering tests, linting and security.
>
> But the number that matters is the **37 safety properties**, because the tests are grouped by
> the property each one exercises.
>
> 'Conflict detection: fourteen out of fourteen.' 'Absent is not normal: twenty-four out of
> twenty-four.' Those are claims about the system.
>
> '339 passed' is not evidence of anything. A number that cannot fail informatively is not a
> measurement.
>
> And one more thing on this slide: **seven well-motivated changes were tested and rejected**
> on measurement rather than preference — each reported with its outcome. A method that records
> only the hypotheses that survived gives you no way to judge it."

---

## 21 · From notebook to prototype  (15:55 – 16:30)

> "It runs. FastAPI, containerised, running as a non-root user, with a health check that
> reports whether each model actually loaded — not merely that the server answered.
>
> Accounts per physician, hashed passwords, a stored patient record, an interface in English
> and in French, and every check running automatically on every change.
>
> And the line at the bottom is the one I want on the record: **technical deployment is
> demonstrated. Hospital installation and prospective clinical validation have not been
> attempted.** Those are different claims, and I am only making the first."

---

## 22 · Live demo  (16:30 – 17:30)

> "Rather than describe it, let me show you.
>
> Sign in. A patient. Her observations — and watch what happens to the values I leave blank.
> The scan. The assessment. The alerts. And her record, which is still there tomorrow."

*(during the demo, narrate only these four moments)*

> "**Ten values left blank — each recorded as not measured, never as normal.**"
>
> "**I graded her Low. The system suggests High.** It does not overrule me and it does not go
> quiet — it records that we disagree, and carries that into the assessment."
>
> "**Before it has read the scan, every finding says 'not read yet'** — not 'negative'."
>
> "**And the scan is stored with the reading the model made of it.**"

---

## 23 · Closing  (17:30 – 18:00)

Say this to the room, not to the screen.

> "Let me finish with what this system can and cannot do.
>
> **It can** assemble the evidence on a patient, grade her urgency, read three organ systems,
> and tell you plainly what is missing.
>
> **It cannot** exclude a pneumothorax. It cannot confirm a normal gallbladder. It cannot
> replace an echocardiogram.
>
> And **it never** makes the clinical decision. That stays where it belongs.
>
> The goal was never to replace clinical expertise. It was to make multimodal evidence easier
> to reach, easier to question, and harder to misread at the bedside — for the patient we
> started with, at two in the morning, when you have minutes.
>
> Thank you. I am happy to take questions."

---

## Questions you should expect

| question | answer |
|---|---|
| "Auto-US reports 86.7% — yours is 63%." | Different task, different dataset, their own benchmark. The comparison in this deck is of capabilities, not performance, and that is stated on the slide. |
| "Why are the accuracies modest?" | Small case counts, and splitting by patient rather than by file. Both are choices that lower the number and make it mean something. |
| "Why two triage models?" | Different feature spaces. The deployable one is less accurate and has a lower dangerous-miss rate. |
| "Is it validated?" | It is **verified**, on retrospective data. It is not clinically validated, and no patient has been assessed with it. |
| "What happens if the AI is wrong?" | The alerts do not depend on it — they are computed before the language model runs. And where the clinician and the model disagree, the system records the disagreement rather than resolving it. |
| "Could this be used tomorrow?" | No. It is a prototype. What it demonstrates is that the architecture works and that the limitations are representable. |

---

## Two things the slides no longer say — say them anyway

The current deck dropped these between versions. Both are in the script above, and both matter
more to a clinical audience than any metric on the slide they were removed from.

1. **Slide 13, lung.** The slide now reads only *"Pneumothorax is not modelled."* The earlier
   version added *"cannot be excluded, and is reported as not assessed, never absent."* Say the
   full sentence — "not modelled" alone does not tell a clinician they cannot rule it out.

2. **Slide 17, gallbladder.** The *"no healthy class"* limitation is gone from the slide
   entirely. It is the single most important clinical caveat of that module, and its absence is
   the one thing in this deck that could actually mislead. Say it out loud.
