# Speaking script — internship validation, Ms. Aroua SHARAOUI

**Deck:** `Internship-Validation-Presentation.pptx` · title + 9 narrative slides · 10 minutes
**Weighting:** architecture, technical work and results take 265 of the 600 seconds — 44% of
the talk. That is deliberate: those are the slides that show you built the system rather than
described an assignment.

Every figure spoken below appears in the deposited report. Nothing here is new material.

| Slide | Ends at | Seconds |
|---|---|---|
| 1 · Title | 0:20 | 20 |
| 2 · The clinical problem | 1:15 | 55 |
| 3 · Host organisation & context | 2:00 | 45 |
| 4 · Objectives & solution | 2:50 | 50 |
| **5 · Architecture** | **4:20** | **90** |
| **6 · Technical work** | **5:50** | **90** |
| **7 · Results** | **7:15** | **85** |
| 8 · Application & MLOps | 8:30 | 75 |
| 9 · Challenges & skills | 9:25 | 55 |
| 10 · Assessment & perspectives | 10:00 | 35 |

**If you are running late:** cut the second paragraph of slide 8 and the skills column on
slide 9. Never cut slides 5, 6 or 7.

---

## 1 · Title — 0:20

> "Good morning. I'm Mariem Brik. I spent my end-of-year internship at Esprit Tech, from the
> first of July to the twenty-third of September, building POCUS-Emergency — a multimodal
> decision-support assistant for emergency ultrasound. I'll spend most of today on the
> architecture, the technical work and the results."

---

## 2 · Why POCUS needs assistance — 1:15

> "Point-of-care ultrasound is fast, portable, already at the bedside. What it isn't is
> self-interpreting.
>
> Four difficulties." *(move across the tiles)* "It depends on who's holding the probe. The
> evidence is fragmented — imaging, vitals, labs and triage sit in separate places and the
> clinician assembles them mentally. Each model scores confidence on its own scale, so two
> confidences can't be weighed against each other. And a language model asked to summarise
> the evidence will invent some of it.
>
> I addressed three of those four. Operator dependence I did not address, and I'll come back
> to that.
>
> And this line from the STMU is the one the whole architecture is built on —" *(pause)* "— an
> examination never performed and an examination that came back negative are different facts.
> A system that conflates them is worse than no system."

---

## 3 · Where the work was done — 2:00

> "Esprit Tech is ESPRIT's research entity. That mattered: it's a research setting, so the
> deliverable is the *evidence* for an answer as much as the software. It's why a negative
> result counts as a result in this project.
>
> The STMU, the Tunisian society for emergency medicine, defined the clinical problem.
>
> Twelve weeks, individual — all the design, implementation and evaluation are mine — with a
> fixed review every Monday. Python, PyTorch, scikit-learn and XGBoost, training on Colab.
>
> And the scope was agreed at the start: one organ system in depth rather than four shallow
> prototypes. A technical MVP. I'll keep returning to that word."

---

## 4 · Objectives and the proposed solution — 2:50

> "Four objectives: make uncertainty visible, keep the decision with the clinician, record what
> was *not* measured as not measured, and escalate on confidence, severity and completeness.
>
> And the solution — this is the key design decision of the whole internship. I did not try to
> build a better classifier. I built the layer *above* several of them.
>
> Several perception models cooperate with the patient's structured data, under an explicit
> account of what each one can and cannot support. One workflow, several sources of evidence,
> one decision.
>
> Which changes what counts as success. A module is useful to this system when its output
> carries a trustworthy statement of its own reliability — not merely when its headline metric
> is high."

---

## 5 · The multi-agent architecture — 4:20  ★ 90 seconds

*Slow down here. This is the slide that proves you designed the system.*

> "This is the architecture. Read it top to bottom.
>
> The patient enters, and two agents run in parallel. A triage agent asks 'how urgent is this
> patient?' from vitals, chief complaint and age. An ultrasound agent asks 'what does the
> imaging show?' and routes the study to the right organ model.
>
> Both write into a clinical state builder — and that's the component everything else rests on.
> It holds findings, confidence, and crucially *what is missing*. You can see the annotation on
> the diagram: absent is not normal. That's the safety boundary.
>
> From there, retrieval over a curated corpus, then the clinical reasoning agent, and two
> outputs: a ranked differential, and an escalation decision.
>
> Four things make this more than a pipeline.
>
> First, one output contract. A segmentation network, two classifiers and a tree ensemble all
> write through a single validated schema — four rules reject any report that would be
> ambiguous downstream. The reasoning layer never needs to know which model produced what.
>
> Second, four finding states, not two. Detected, screened-negative, unreliable, and never
> assessed.
>
> Third — and this is the one I'd most want you to take away — the safety decision is computed
> *before* the language model runs, from the structured state. Nothing the model does can
> change it, including failing entirely. I tested that with a deliberately broken backend.
>
> Fourth, evidence is cited by identifier, from an enumerated list of facts the state actually
> holds. There's no identifier for an invented observation.
>
> And at the bottom: declared limits propagate. The gallbladder model has no healthy class. The
> lung model doesn't cover pneumothorax. Those declarations reach the escalation policy — so a
> scan where nothing fires *escalates*, rather than reading as a normal study. That's the
> inverse of what a naive assembly does."

---

## 6 · Data, models and experimentation — 5:50  ★ 90 seconds

> "Four datasets, one per module.
>
> Triage on four pooled emergency-department datasets — 164,700 encounters, structured data,
> XGBoost, three urgency tiers. Cardiac on CAMUS — a U-Net with an EfficientNet-B0 encoder.
> Gallbladder on UIdataGB. Lung on the public POCUS collection, EfficientNet-B0, multi-label.
>
> Now look at the two right-hand columns, files and cases, and at the chart." *(point)*
>
> "The gallbladder dataset has ten thousand six hundred images — and two hundred and twenty
> patients. That's about forty-eight near-duplicate images per case. If I had split that
> dataset by file, the same patient would appear in training and in test, and the accuracy I
> reported would have been fiction.
>
> So the rule that governs every figure in this report is: split by patient, never by image.
> None of the three imaging datasets provides a case identifier — I had to reconstruct it, from
> directory structure, from metadata, and for the lung set from a filename heuristic.
>
> That work lowered two of my own results. Those are the ones I reported.
>
> Second thing on this slide: calibration. Four modules, four different methods — Platt,
> isotonic, temperature — chosen per module because the shape of the miscalibration differed.
> That isn't decoration. Calibration is what makes four heterogeneous models comparable to one
> another; a threshold of 0.80 means nothing unless 0.80 means the same thing whichever module
> produced it.
>
> And two numbers on the right. Seven changes tested and rejected because the measurement said
> no. And four defects found simply by making the notebook code importable — I'll come back to
> those."

---

## 7 · Results — 7:15  ★ 85 seconds

> "One caution before the numbers: these metrics are not comparable with each other. A macro-F1,
> an AUROC and a balanced accuracy measure different things on different tasks. What *is*
> comparable is how far each sits from its own chance baseline.
>
> Read that way: triage 0.567 against a chance of 0.333. Lung 0.788 AUROC against 0.5. Cardiac
> 63.4% balanced accuracy against 33.3%. Gallbladder 59.7% against 20% — roughly three times
> chance on a five-class problem.
>
> I use balanced accuracy deliberately. On the cardiac cohort, 66 of 100 patients fall in one
> ejection-fraction band, so predicting that band for everyone scores 66% while discriminating
> nothing — higher than my model's 65%. Plain accuracy would have flattered me.
>
> On the cardiac row, I want to be straightforward. The *segmentation* is strong — Dice of
> 0.928 for the left ventricle, very close to the published nnU-Net benchmark. But segmentation
> isn't what the agent outputs. It outputs an ejection-fraction band, and that's the weaker
> number in the table. Quoting the stronger one would overstate what the system delivers.
>
> On the right — the result I'm proudest of. With evidence written as free text, the model
> produced six unsupported outputs across five test cases and the safety layer withheld three
> differentials. When I changed the interface so citations had to be identifiers from an
> enumerated list, that went to zero and zero. The failures didn't become easier to detect —
> they became impossible to express.
>
> And the honest conclusion: none of these four is accurate enough to be trusted alone. The
> architecture is built so that none of them ever has to be."

---

## 8 · The application, integration and MLOps — 8:30

> "This is a running service, not a notebook. Every value on these screens is computed by the
> pipeline.
>
> On the left, the clinical state as the physician sees it. Four states for the POCUS findings —
> b-lines detected at 0.82, consolidation *screened and not detected*, pneumothorax *not
> assessed, not modelled*. And eight laboratory values each labelled 'Not measured' rather than
> left blank. A blank cell reads as normal. 'Not measured' cannot.
>
> In the middle, the alert I'd point you to: the clinician graded this patient low urgency, the
> cardiac module reported severe dysfunction at 0.74. The system records that they disagree and
> states it cannot determine which is correct — rather than silently picking one.
>
> Below that, the French interface — the same computed values, rendered bilingually.
>
> On the right: FastAPI, Docker, CI on every change, dependency and code scanning. 339 automated
> tests plus 150 end-to-end regression checks over ten frozen cases.
>
> And the promotion gate. I doubled the training data. Macro-F1 went up seven points — and
> recall on pleural effusion went *down*. A gate comparing headline performance would have
> deployed a model that misses more pleural effusions than the one it replaced. Mine rejected
> it."

---

## 9 · Challenges, and what I did about them — 9:25

> "Five, each with what I actually did.
>
> GPU time was intermittent — so I estimated changes analytically before spending a run on
> them. That produced a better method than unlimited compute would have.
>
> No documented case unit — so I reconstructed it, and reported the lower figures.
>
> A gallbladder class whose contents contradicted its label — found only by sampling one frame
> per case across the whole folder. My first inspection had passed it. I excluded the class and
> reduced the taxonomy to five.
>
> A hypothesis I was confident about, disproved by measurement — the cardiac generalisation gap
> wasn't a labelling convention. I abandoned it and reported the reversal.
>
> And the most expensive one. The lung calibrators were computed during training and never
> written to a file. Everything downstream fell back to a default threshold, and the system
> reported every single study as negative — with no error and no symptom. The calibrators are
> still lost. Research code that cannot be imported cannot be tested."

---

## 10 · Final assessment and perspectives — 10:00

> "Achieved: uncertainty is visible, absent tests are recorded as absent, the clinician keeps
> the decision, escalation is deterministic.
>
> Partial: explainability — I showed attention is concentrated, not that it falls on the
> correct anatomy, and that's what the objective asked for.
>
> Not demonstrated: anything about time-to-diagnosis or diagnostic error. Those need a clinical
> study.
>
> Which is where this goes next: more organs, video instead of still frames, external
> validation, and a prospective clinical evaluation.
>
> And the sentence that matters most — this is a technical MVP. It has not been validated
> against clinical outcomes and is not a diagnostic device. Stating that precisely is part of
> the result, not a disclaimer attached to it.
>
> Thank you. I'm happy to take your questions."

---

# Likely questions

**"Why is the accuracy so low?"**
> Small case-level datasets — 165 lung cases, 199 gallbladder, 100 cardiac — and I split by
> patient rather than by image, which is the honest split and gives lower numbers. The
> gallbladder set has about 48 near-duplicate images per patient; a file-level split there
> would have inflated the result badly.

**"Why didn't you use more data?"**
> I tried. Adding the external cardiac collection degraded in-domain performance without
> closing the gap, so it was rejected. It's one of the seven rejections in the report.

**"What is actually yours in this, versus standard architectures?"**
> The model architectures are standard and I don't claim them. What I built is the layer above:
> the shared output contract, calibration carried end to end, the explicit representation of
> absence, the deterministic escalation policy, and the evidence interface that makes
> fabrication unrepresentable.

**"Why three agents rather than one model?"**
> Because the safety-critical decision must not depend on a language model. Separating
> perception from reasoning lets me compute escalation from the structured state before the
> model runs — and verify it with a failing backend.

**"What would you do differently?"**
> Write every artefact to disk from day one, and make the training code importable from the
> start. Both of my most expensive problems came from that single root cause.

**"Is it usable in a hospital?"**
> No, and I'd want to be clear about that. It's an MVP built on public teaching collections,
> with no prospective evaluation and no outcome validation. The next step is a clinical study,
> not more model tuning.

**"You said you didn't address operator dependence — why not?"**
> Every model here was trained and evaluated on curated images. Measuring operator dependence
> needs bedside acquisitions of varying quality from clinicians of varying experience, which
> this project didn't have access to. It's acknowledged in the corpus but not measured, and I'd
> rather say that than imply otherwise.
