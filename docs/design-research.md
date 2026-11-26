# Vazam UX research — 11 October 2026

Update, 12 October: the user has released the original brand, colour and navigation constraints. The historical recommendations below informed 0.4.1; the next direction is being investigated in [the concept study](ux-study/README.md). No new direction has been validated with participants yet.

## Direction

Keep the dark purple/pink identity and four-tab navigation. Make listening effortless, then make the result worth exploring: character → actor → other verified roles. The product should answer both “Who's that voice?” and “Where have I heard them before?”

This is a research proposal, not an implemented redesign. Priorities below combine observed defects, published guidance, and design hypotheses; hypotheses need user validation.

## Evidence and limits

Explored the existing 0.4.0 web preview in Chromium at 390×844 and 320×568. Exercised Listen, expanded options, empty Library, a locally seeded failed discovery, retry navigation, Discover filters/search, and Settings. Catalogue requests used the existing service; the failed discovery was a browser-local fixture. No production records were modified. No browser page errors occurred.

Inspected screenshots of Home, expanded options at the smaller viewport, Discover, and Settings, plus current screen code. Reference inspection included Apple's official Shazam result screenshot and published interaction guidance. This was not an Android microphone, playback, TalkBack, or physical touch test. Browser control dimensions are screening evidence, not native hit-area measurements.

Audit script: `/tmp/vazam-ux-audit.cjs`. Screenshots: `/tmp/vazam-ux-{home,advanced,small,empty-library,discover,search,settings}.png`. These are temporary local artifacts, not committed assets.

## Priority findings

### 1. Repair retry and access states first

**Observed functional defect:** Library → failed discovery → Try again returns to Library. Results uses `navigation.goBack()`, so the action depends on where the result was opened. Expected: enter Listen, ready for a new recording, retaining any applicable show filter. Do not start the microphone automatically.

**Observed misleading state:** Settings says “Listening as a guest” and “No account needed to listen” without checking whether a usable guest session exists. The current private beta has guest recognition disabled. Show the actual state: invitation connected, guest available, reconnecting, or invitation required. Present an actionable connection state before someone tries to record. Keep version/build information in Settings.

### 2. Simplify Listen without hiding useful actions

**Observed:** the main mic is clear and distinctive, but Connect and Characters compete in the header. Characters actually opens the show selector. Expanding Advanced inserts controls above the mic; at 320×568, the mic instruction and subsequent actions fall below the visible content area. “Strip SFX” and “All shows (open search)” expose technical language.

**Proposed:** keep a stable mic position, “Identify a voice” instruction, a short capture hint, an optional selected-show chip, and visible secondary “Upload audio” and “Listening options” actions. Put less frequent controls into an accessible sheet. Rename Characters to “Choose a show” where that is its actual purpose. Keep the short audio-use disclosure near the action and detailed privacy information one tap away.

This applies [progressive disclosure guidance](https://www.nngroup.com/articles/progressive-disclosure/): make the common task obvious while keeping secondary controls findable. A recent-discovery card below the main action is a hypothesis worth testing, not a reason to crowd the recording screen.

### 3. Make capture and waiting understandable

**Code observation:** the recording bars use fixed heights; they do not indicate whether sound is reaching the microphone. Processing copy also explains differences between invitation and background-capable request paths.

**Proposed:** drive a modest level indicator from actual audio amplitude, with a static alternative for reduced motion. Show genuine stages—Listening, Uploading, Matching—with elapsed time when helpful. Offer cancellation only where the underlying operation supports it. Explain whether leaving the screen is safe based on the active request path. Never invent a percentage, time estimate, silence diagnosis, or background-processing promise.

[NN/g's progress guidance](https://www.nngroup.com/articles/progress-indicators/) supports immediate feedback and more informative treatment for longer waits. Validate this against real recognition latency; a decorative spinner cannot explain every stage.

### 4. Turn the result into the main discovery experience

**Observed in current result implementation:** identity, confidence, saving, sharing, and feedback exist, but onward exploration depends heavily on opening the actor profile. Uncertain results offer the same generic clearer-recording advice.

**Proposed hierarchy:** character artwork and name; show and language; explicitly linked voice actor; concise certainty explanation; then a small “You've heard this voice in…” shelf using verified credits. Keep Save and Share secondary. Distinguish adding a favourite from automatic history so “saved” has one meaning.

[Shazam's official guide](https://support.apple.com/en-is/guide/shazam/dev9748744b6/web) and its result screenshot show a useful pattern: a recognised identity leads directly to more artist content, with history saved automatically. Transfer that relationship to actor credits while clearly distinguishing a browsable role from a voice Vazam can currently recognise.

For no match, offer a fresh recording, show selection, and catalogue browsing. Say that the voice may not yet be covered. Only diagnose silence, overlap, or unsupported language when evidence supports that diagnosis. “Wrong match” should lead to useful recovery choices after acknowledging the feedback.

### 5. Make Discover and Library feel like a personal collection

**Observed:** Discover mixes recognition-supported and metadata-only shows in one list, labelled with implementation terms. Library rows are primarily text with repeated Save/Delete actions.

**Proposed:** clearly separate “Voices available to try” from “Browse cast”; explain experimental coverage in plain language. Use cast artwork and consistent show → character → actor links. In Library, add compact artwork, readable date groups, and a clear favourite toggle. Put infrequent deletion in an accessible row menu and support undo where feasible. Preserve clear destructive confirmation for account deletion.

These are design hypotheses. Measure whether people can find a recognisable show and return to a previous discovery without needing explanations.

## Touch and accessibility checks

The preview measured header buttons at 34 CSS px high and visually scaled switches at 15–20 CSS px high. Confirm native hit regions before calling these Android failures. [Android's guidance](https://support.google.com/accessibility/android/answer/7101858?hl=en) recommends at least 48×48 dp touch targets; the hit region can exceed the visible icon. Verify native labels, focus order, selected tabs, large text, reduced motion, and recording-status announcements on device.

## Interaction acceptance criteria

- **Retry:** from live results or Library, Try again opens Listen with the relevant filter and no automatic recording. Back still returns predictably.
- **Listening options:** opening options does not relocate the main action underneath the user's finger. Back dismisses the sheet first; focus returns to its trigger; options remain reachable with large text and the keyboard open.
- **Processing:** displayed stages reflect actual state. Network failure offers a valid next step. Navigating away never promises preservation for a request path that cannot provide it.
- **Results:** character, actor, and show remain distinct; each linked item opens the correct entity. Unknown credits and confidence are not fabricated. Metadata-only roles never imply recognition support.
- **Empty/search states:** explain the absence of results and offer a relevant action. Clearing search restores the catalogue or collection. Favourite state persists across reopening.

## Suggested implementation order

1. Fix retry routing, truthful connection states, ambiguous labels, and native touch targets.
2. Redesign Listen/options and the result-to-actor journey together; verify recording and recovery on Android.
3. Improve collection rows and catalogue discovery after testing the core flow with a few people unfamiliar with Vazam.

Suggested usability tasks: identify a supported clip; recover from a no-match; find another role by the actor; favourite a discovery and retrieve it later. Record task completion, confusion, and recovery paths. Avoid declaring success from visual polish alone.

All linked references were accessed on 11 October 2026. Shazam was inspected through official documentation and imagery, not through an interactive installation. AniList and Behind the Voice Actors could not be inspected successfully and are not used as evidence.
