# Vazam concept study — 12 October 2026

## Status

Two interactive prototypes and the study materials are ready for a pilot. **No participants have been tested. No hypothesis is validated.** DOM interaction checks passed; browser rendering is unverified because current workspace permissions prevent both browser launch and listening sockets. This is a research artifact, not an Android update or a production redesign.

The user explicitly released the existing brand, palette and interface constraints. The working audience is anime viewers hearing a familiar Japanese voice; this assumption remains open to correction. No recruitment or external messages have been sent.

## Open the prototypes

Download `index.html` and open it in a browser. It is a single offline-capable file, without dependencies, microphone access, analytics, sign-in or network requests. Official credit links open external sites only if clicked. Recognition and waiting time are explicitly simulated. Collection data is stored in that browser only, separately for A and B, with an in-memory fallback when storage is unavailable.

- **A:** starts on Listen with a prominent recognition control.
- **B:** starts on Explore with cast content and a compact recognition control.
- Both have identical content, result pages, navigation order, palette and typography. Each exposes both Listen and Explore; only the initial page differs. This tests opening-screen priority, not two entirely different apps.
- The launcher has facilitator links for possible-match, no-match and offline scenarios, plus reset controls. Reset before each new participant. Do not show the comparison launcher or facilitator controls during the first task.
- Normal file URLs can append `?concept=A` or `?concept=B`. Add `&scenario=none` or `&scenario=offline` to select a simulated outcome. Alternatively use the launcher links.

## Questions and evidence needed

| Hypothesis | What to observe | What this study cannot establish |
|---|---|---|
| A focused opening makes recognition easier to find | First action, hesitation, assistance, wrong turns on the first exposure | Population-level speed advantage or real capture success |
| Actor connections provide a useful next step | Unprompted exploration before a directed task; then ability to find another credit | Retention, repeat use, or demand merely from completing an assigned task |
| People understand uncertainty | Their explanation of a possible match and whether a cast credit identifies their recording | Recognition accuracy or confidence calibration |
| Three navigation destinations are sufficient | Retrieving a discovery and locating settings/about without help | Superiority over four tabs; the current app is not a controlled third condition |
| A neutral visual treatment improves comfort | Optional comments after all tasks, then later testing on real phones and in different lighting | A winning brand/palette; both variants deliberately share styling |

Brand naming, palette preference and photo/art direction are deferred until the task hierarchy has evidence. Typography posters are placeholders; they do not test recognition through actual character artwork.

## Participants and session design

Start with one pilot participant to check the wording and prototype. Exclude that pilot from the comparison if tasks change. Then aim for six first-time users who watch anime: a mix of casual viewers and people who look up voice actors. This is a small formative round, not a statistical A/B test. Include users with relevant access needs and their own assistive setup where possible; do not describe this as an accessibility study if none take part.

Alternate order: P01 A→B, P02 B→A, P03 A→B, P04 B→A, P05 A→B, P06 B→A. Record first-exposure findings separately. Familiarity with the second version prevents treating it as another independent first-use observation. Both use the same cast to avoid content confounds; that introduces learning, which must remain visible in the analysis.

Concept B exposes the actor and related role before recognition. That is part of the landing treatment, but it primes later credit comprehension. Do not attribute a later B advantage to the identical result page. For a clean result-copy follow-up, recruit fresh participants and start directly at the result screen.

Allow roughly 20–30 minutes. Record only participant codes and observations; request consent before recording audio/video, and skip recording if declined. No names are needed in the worksheet. Do not fabricate participants with agents or count automated runs as user evidence.

## Facilitator script

Introduction: “We’re trying two early versions of an app. We’re checking the design, not testing you. The voice recognition is simulated and won’t use your microphone. Please use it as you normally would and tell me what you’re thinking. Some cast content is more complete than in the current app.”

Warm-up: “Tell me about the last time a voice in a show sounded familiar. What did you do?” Record their actual experience; do not presume that identifying actors matters to them.

Present each task separately, without mentioning interface labels or pointing at controls:

1. **First use:** “You’re watching an anime and a character’s voice sounds familiar. Use this app to find out who it might be.” Start on the assigned concept, possible-match scenario. The sample result is predetermined. Observe the first action and any assistance.
2. **Interpretation:** “What does this result tell you? What, if anything, would you do next?” Wait for their answer and allow about 30 seconds of exploration before prompting about another role. Record voluntary continuation separately from assigned task completion.
3. **Connections:** “Find another character performed by the same person.” Then ask, “What does this page tell you about the voice you just heard?” Do they distinguish a verified credit from an uncertain recognition suggestion?
4. **Return later:** “You want to keep this discovery handy and show it to a friend later. Set that up, then find it again after leaving this screen.” Let them choose automatic history or a favourite; both can meet the goal. Ask what they expect to persist. Do not force a favourite tap as the only success criterion.
5. **Recovery:** Switch to the no-match scenario with the same concept. “This attempt didn’t identify the voice. Continue as you would at home.” Observe whether they understand the limitation and can take a useful next step. Repeat the offline scenario only if time allows; do not conflate network errors with missing catalogue coverage.

Repeat core tasks with the second concept, marking repeat exposure. Finish: “Which would you choose for the situation you described earlier, and why? What would stop you using either?” Ask about appearance only after behaviour and comprehension, to avoid making this a colour-preference vote.

Stay quiet when someone hesitates. Use neutral probes such as “What are you looking for?” Record any assistance and its exact wording. If stuck for about a minute, ask what they expected, help them continue, and mark the task assisted. This is a facilitation rule, not a universal usability benchmark.

## Decisions after observation

- Fix any blocker before the next round. If the same confusion appears independently in two sessions, treat it as a strong reason to revise; this is a project decision rule, not statistical significance.
- Compare unassisted first actions and explanations before stated preference. Retain participants’ words and context instead of averaging everything into an invented UX score.
- If A makes recognition clear while B attracts browsing, consider focused Listen as the default with an accessible Explore destination. That is a candidate interpretation, not a preselected winner.
- If people do not voluntarily explore credits, do not conclude that a larger discovery home will improve retention. Investigate actual repeat-use needs.
- If people read “possible” as confirmation or treat Krillin as another match, revise hierarchy/copy and retest with fresh users.
- If findings conflict or differences are small, retain the simpler implementation and test the unresolved question. Do not force a winner from six people.

Use `observations.csv`. It contains headers only because there are no human observations yet. Produce findings as observation → interpretation → decision → remaining uncertainty.

## Evidence and verification

- `node docs/ux-study/check.cjs` passed for A/B × possible/no-match/offline; collection persistence, favourite state, linked credits, cancellation, browser-history logic, simulated cutoff, and unavailable storage. Uses the existing app's jsdom and fake timers; no packages added. These are DOM/state checks, not rendered-layout or accessibility results.
- An independent static reviewer identified transient processing entries replaying on Back, missing failed attempts in Collection, and unconstrained microphone SVG sizing on Explore. Fixed all three; also added initial favourite toggle semantics.
- Browser launch failed with `Operation not permitted`; local HTTP serving failed for the same permission reason. No screenshot, touch-size, keyboard-layout, zoom or screen-reader claim is made. Before participant sessions, open both concepts on the test phone and desktop; check 320px width, long text, keyboard focus, browser Back and real storage behaviour. Treat the first session as a pilot until these pass.
- No installed Android code, backend, production catalogue or deployed website was changed in this research pass.

## Sources

Accessed 11–12 October 2026. These support methods/content, not a claim that either concept works better:

- [GOV.UK: moderated usability testing](https://www.gov.uk/service-manual/user-research/using-moderated-usability-testing): observed its published task-design and facilitation guidance. Adaptation: relevant participants, neutral tasks, observation and a discussion guide. It also notes limits of dummy data.
- [NN/g: task scenarios](https://www.nngroup.com/articles/task-scenarios-usability-testing/), published 12 January 2014: read guidance on realistic actionable goals without prescribing interface steps. Adaptation: “keep it handy” rather than “tap favourites.”
- [GOV.UK: planning user research](https://www.gov.uk/service-manual/user-research/plan-user-research-for-your-service): read guidance on explicit research questions, relevant groups and proportionate methods. Adaptation: a bounded formative round before a larger redesign.
- [Aoni Production: Mayumi Tanaka](https://www.aoni.co.jp/search/tanaka-mayumi.html): opened the actor's official agency profile; it lists ONE PIECE/Luffy and Dragon Ball/Krillin. The prototype adds the verified Krillin connection only as a study fixture, not as live catalogue or recognition coverage. Official ONE PIECE and Toei cast-page search excerpts corroborate credits, but direct page fetches returned 403; no interactive inspection of those sites is claimed.
