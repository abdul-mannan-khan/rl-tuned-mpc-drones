# VISUAL WORKFLOW GUIDE
## Simple Flowcharts for Project Tracking

---

## 🔄 COMPLETE WORKFLOW FLOWCHART

```
┌─────────────────────────────────────────────────────────────┐
│                     PROJECT LIFECYCLE                        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │   INITIAL SETUP  │
                    │   (Do Once)      │
                    └──────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
                    ▼                   ▼
        Create directory        Download tracking
        structure & git         files to root
                    │                   │
                    └─────────┬─────────┘
                              ▼
                    ┌──────────────────┐
                    │   DAILY CYCLE    │
                    │   (Repeat)       │
                    └──────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
        ┌───────────▼──────────┐ ┌─────▼──────────┐
        │   START SESSION      │ │  END SESSION   │
        │   (Read Files)       │ │  (Update Files)│
        └───────────┬──────────┘ └─────┬──────────┘
                    │                   │
                    ▼                   ▼
              ┌──────────┐      ┌──────────────┐
              │   WORK   │─────>│ UPDATE DOCS  │
              │          │      │ & GIT COMMIT │
              └──────────┘      └──────────────┘
                    │                   │
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │   SHUT DOWN PC    │
                    │   (Files saved)   │
                    └─────────┬─────────┘
                              │
                    ┌─────────▼─────────┐
                    │   RESTART PC      │
                    │   (Resume cycle)  │
                    └───────────────────┘
                              │
                              │ Upload files
                              │ to AI assistant
                              ▼
                    ┌───────────────────┐
                    │  ASSISTANT READS &   │
                    │  PROVIDES CONTEXT │
                    └───────────────────┘
                              │
                              ▼
                    Return to DAILY CYCLE
```

---

## 🚀 START SESSION FLOWCHART

```
┌────────────────────────────────────────────────┐
│         YOU OPEN YOUR PC & PROJECT             │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  cd ~/rl_mpc_drones │
            │  git status         │
            └─────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │  Are you using AI assistant today? │
        └──────────────────────────────┘
                │              │
          YES   │              │ NO
                ▼              ▼
    ┌────────────────────┐    Skip to
    │  Upload to AI assistant: │    "Read Files"
    │  1. NEW_SESSION_   │
    │     BRIEFING.md    │
    │  2. PROJECT_STATE_ │
    │     TRACKER.md     │
    │  3. PROGRESS_LOG   │
    │     .md            │
    └────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  Ask AI assistant:               │
    │  "Please review my         │
    │   tracking files and       │
    │   brief me on where        │
    │   we are in the project"   │
    └────────────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  AI assistant Responds:          │
    │  - Current phase           │
    │  - Last session summary    │
    │  - Next actions            │
    │  - Blockers (if any)       │
    └────────────────────────────┘
                │
                └────────┐
                         │
            ┌────────────▼────────────┐
            │     Read Files:         │
            │  1. NEW_SESSION_        │◄───── If not using AI assistant
            │     BRIEFING.md (60s)   │
            │  2. PROJECT_STATE_      │
            │     TRACKER.md (2min)   │
            │     - Current Status    │
            │     - Immediate Next    │
            │  3. PROGRESS_LOG.md     │
            │     Last entry (2min)   │
            └────────────┬────────────┘
                         │
                         ▼
            ┌─────────────────────────┐
            │  You now understand:    │
            │  ✓ Current phase        │
            │  ✓ What you did before  │
            │  ✓ What to do next      │
            │  ✓ Any blockers         │
            └─────────────────────────┘
                         │
                         ▼
            ┌─────────────────────────┐
            │    START WORKING! 🚀    │
            └─────────────────────────┘
```

---

## 🔚 END SESSION FLOWCHART

```
┌────────────────────────────────────────────────┐
│         YOU FINISH WORKING FOR THE DAY         │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Gather your notes  │
            │  from work session  │
            └─────────────────────┘
                       │
                       ▼
    ┌────────────────────────────────────────┐
    │        STEP 1: Update Progress Log     │
    │        (10 minutes)                    │
    ├────────────────────────────────────────┤
    │  1. Open PROGRESS_LOG.md               │
    │  2. Scroll to bottom                   │
    │  3. Copy session template              │
    │  4. Fill in ALL sections:              │
    │     - What I Did Today                 │
    │     - Decisions Made                   │
    │     - Challenges & Solutions           │
    │     - Test Results                     │
    │     - Lessons Learned                  │
    │     - Tomorrow's Goals                 │
    │     - Time Breakdown                   │
    │  5. SAVE FILE                          │
    └────────────────────────────────────────┘
                       │
                       ▼
    ┌────────────────────────────────────────┐
    │    STEP 2: Update State Tracker        │
    │    (5 minutes)                         │
    ├────────────────────────────────────────┤
    │  1. Open PROJECT_STATE_TRACKER.md      │
    │  2. Update "CURRENT PROJECT STATUS":   │
    │     - Overall progress %               │
    │     - Current phase progress bar       │
    │     - Phase status                     │
    │  3. Add entry to "DAILY PROGRESS LOG"  │
    │  4. Update "IMMEDIATE NEXT STEPS"      │
    │  5. Update current phase section:      │
    │     - Mark completed exit criteria ✓   │
    │     - Update notes                     │
    │  6. SAVE FILE                          │
    └────────────────────────────────────────┘
                       │
                       ▼
    ┌────────────────────────────────────────┐
    │        STEP 3: Git Commit              │
    │        (2 minutes)                     │
    ├────────────────────────────────────────┤
    │  git add .                             │
    │  git commit -m "Session X: [summary]"  │
    │  git log --oneline -3                  │
    └────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Is phase complete? │
            └─────────────────────┘
                │              │
          YES   │              │ NO
                ▼              ▼
    ┌────────────────────┐    Skip to
    │  STEP 4: Checkpoint│    "Done"
    │  (5 minutes)       │
    ├────────────────────┤
    │  1. Create file:   │
    │     checkpoints/   │
    │     phase_XX_      │
    │     checkpoint.yaml│
    │  2. Fill template  │
    │  3. git add & commit│
    │  4. git tag phase-X│
    │     -complete      │
    └────────────────────┘
                │
                └────────┐
                         │
                         ▼
            ┌─────────────────────┐
            │    DONE! ✅          │
            │  Ready to shut down  │
            └─────────────────────┘
```

---

## 🔄 SHUT DOWN & RESTART FLOWCHART

```
┌────────────────────────────────────────────────┐
│              YOU SHUT DOWN YOUR PC             │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Tracking files are │
            │  saved to disk      │
            │  (already committed │
            │   to git)           │
            └─────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │   PC is OFF         │
            │   (hours/days pass) │
            └─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────────┐
│              YOU RESTART YOUR PC                │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Open terminal      │
            │  cd ~/rl_mpc_drones │
            └─────────────────────┘
                       │
                       ▼
    ┌──────────────────────────────────────┐
    │  Quick check:                        │
    │  git status  (see if clean)          │
    │  git log --oneline -5 (see what done)│
    └──────────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────────┐
        │  Do you need AI assistant's help?  │
        └──────────────────────────────┘
                │              │
          YES   │              │ NO
                ▼              ▼
    ┌────────────────────┐    Go directly
    │  Open AI assistant.ai    │    to reading
    │  Start new chat    │    files yourself
    └────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  Upload these files:       │
    │  1. NEW_SESSION_BRIEFING   │
    │     .md                    │
    │  2. PROJECT_STATE_         │
    │     TRACKER.md             │
    │  3. PROGRESS_LOG.md        │
    └────────────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  Say to AI assistant:            │
    │  "Hi, I'm resuming my      │
    │   RL-MPC drone project.    │
    │   Please read my tracking  │
    │   files and brief me on:   │
    │   1. Current phase         │
    │   2. Last session work     │
    │   3. Next actions          │
    │   4. Any blockers"         │
    └────────────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  AI assistant reads files and    │
    │  provides complete context │
    │  in 1-2 minutes            │
    └────────────────────────────┘
                │
                ▼
    ┌────────────────────────────┐
    │  You now have full context │
    │  and can start working     │
    │  immediately!              │
    └────────────────────────────┘
```

---

## 📝 UPDATE TRACKING FILES FLOWCHART

```
┌────────────────────────────────────────────────┐
│        "HOW DO I UPDATE TRACKING FILES?"       │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Which file to      │
            │  update?            │
            └─────────────────────┘
                       │
            ┌──────────┼──────────┐
            │          │          │
            ▼          ▼          ▼
    ┌──────────┐ ┌──────────┐ ┌──────────┐
    │PROGRESS_ │ │PROJECT_  │ │CHECKPOINT│
    │LOG.md    │ │STATE_    │ │.yaml     │
    │          │ │TRACKER   │ │          │
    │(Every    │ │.md       │ │(Phase    │
    │ session) │ │(Every    │ │ complete)│
    │          │ │ session) │ │          │
    └──────────┘ └──────────┘ └──────────┘
         │            │            │
         ▼            ▼            ▼

┌────────────────┐ ┌────────────────┐ ┌────────────────┐
│PROGRESS_LOG:   │ │STATE_TRACKER:  │ │CHECKPOINT:     │
├────────────────┤ ├────────────────┤ ├────────────────┤
│1. Open file    │ │1. Open file    │ │1. Create new   │
│                │ │                │ │   file in      │
│2. Go to bottom │ │2. Find these   │ │   checkpoints/ │
│                │ │   sections:    │ │                │
│3. Copy session │ │   - CURRENT    │ │2. Copy template│
│   template     │ │     PROJECT    │ │   from bottom  │
│                │ │     STATUS     │ │   of PROGRESS_ │
│4. Fill in:     │ │   - DAILY      │ │   LOG.md       │
│   - What did   │ │     PROGRESS   │ │                │
│   - Decisions  │ │     LOG        │ │3. Fill all     │
│   - Challenges │ │   - IMMEDIATE  │ │   fields:      │
│   - Solutions  │ │     NEXT STEPS │ │   - Metrics    │
│   - Tests      │ │   - Current    │ │   - Decisions  │
│   - Metrics    │ │     phase      │ │   - Challenges │
│   - Lessons    │ │     section    │ │   - Lessons    │
│   - Next goals │ │                │ │   - Time       │
│   - Time       │ │3. Update each: │ │                │
│                │ │   - Progress % │ │4. Save file    │
│5. Save file    │ │   - Status     │ │                │
│                │ │   - Next steps │ │5. Git commit + │
│                │ │   - Exit       │ │   tag          │
│                │ │     criteria ✓ │ │                │
│                │ │                │ │                │
│                │ │4. Save file    │ │                │
└────────────────┘ └────────────────┘ └────────────────┘
         │            │            │
         └──────┬─────┴────────────┘
                ▼
    ┌────────────────────────┐
    │   All files updated!   │
    │   Now git commit       │
    └────────────────────────┘
```

---

## 🤖 ASSISTANT USAGE FLOWCHART

```
┌────────────────────────────────────────────────┐
│       "WHEN & HOW DO I USE ASSISTANT?"            │
└────────────────────────────────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  When to use AI assistant?│
            └─────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         │             │             │
         ▼             ▼             ▼
    ┌────────┐   ┌────────┐   ┌────────┐
    │Resuming│   │Need    │   │Stuck & │
    │project │   │context │   │confused│
    │after   │   │quickly │   │        │
    │break   │   │        │   │        │
    └────────┘   └────────┘   └────────┘
         │             │             │
         └─────────────┼─────────────┘
                       ▼
            ┌─────────────────────┐
            │  Upload these files:│
            └─────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         │             │             │
         ▼             ▼             ▼
    ┌────────┐   ┌────────┐   ┌────────┐
    │NEW_    │   │PROJECT_│   │PROGRESS│
    │SESSION_│   │STATE_  │   │_LOG.md │
    │BRIEFING│   │TRACKER │   │        │
    │.md     │   │.md     │   │        │
    └────────┘   └────────┘   └────────┘
         │             │             │
         └─────────────┼─────────────┘
                       ▼
            ┌─────────────────────┐
            │  Ask AI assistant:        │
            └─────────────────────┘
                       │
         ┌─────────────┼─────────────┐
         │                           │
         ▼                           ▼
┌───────────────────┐    ┌──────────────────────┐
│"Please review my  │    │"I'm stuck on [X].    │
│ tracking files    │    │ Based on my tracking │
│ and brief me on   │    │ files, what should   │
│ where we are"     │    │ I try?"              │
└───────────────────┘    └──────────────────────┘
         │                           │
         └─────────────┼─────────────┘
                       ▼
            ┌─────────────────────┐
            │  AI assistant responds:   │
            ├─────────────────────┤
            │  1. Current phase   │
            │  2. Progress %      │
            │  3. Last session    │
            │     summary         │
            │  4. Next actions    │
            │  5. Blockers        │
            │  6. Suggestions     │
            └─────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  You have full      │
            │  context and can    │
            │  continue working!  │
            └─────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  Work with AI assistant   │
            │  as coding partner  │
            └─────────────────────┘
                       │
                       ▼
            ┌─────────────────────┐
            │  When done, YOU     │
            │  still need to      │
            │  manually update    │
            │  tracking files!    │
            └─────────────────────┘
```

---

## 📂 FILE LOCATION DIAGRAM

```
Your Computer
│
├─ /home/yourusername/
│  │
│  └─ rl_mpc_drones/  ◄─── PROJECT ROOT (save tracking files HERE)
│     │
│     ├─ NEW_SESSION_BRIEFING.md      ◄─── Read first every session
│     ├─ PROJECT_STATE_TRACKER.md     ◄─── Update every session
│     ├─ PROGRESS_LOG.md              ◄─── Update every session
│     ├─ SESSION_STARTER_CHECKLIST.md ◄─── Reference during work
│     ├─ TRACKING_SYSTEM_GUIDE.md     ◄─── How-to guide
│     ├─ PROJECT_AT_A_GLANCE.md       ◄─── One-page reference
│     ├─ SETUP_AND_USAGE_GUIDE.md     ◄─── Setup instructions
│     │
│     ├─ README.md
│     ├─ requirements.txt
│     ├─ .gitignore
│     │
│     ├─ docs/
│     │  ├─ phase_01_simulator/
│     │  ├─ phase_02_pid/
│     │  └─ ...
│     │
│     ├─ configs/
│     │  ├─ pid_default.yaml
│     │  ├─ mpc_crazyflie.yaml
│     │  └─ ...
│     │
│     ├─ src/
│     │  ├─ simulators/
│     │  ├─ controllers/
│     │  ├─ mpc/
│     │  ├─ rl_agents/
│     │  └─ utils/
│     │
│     ├─ tests/
│     │  ├─ test_simulator_capabilities.py
│     │  ├─ test_pid_controller.py
│     │  └─ ...
│     │
│     ├─ results/
│     │  ├─ phase_01/
│     │  ├─ phase_02/
│     │  └─ ...
│     │
│     ├─ checkpoints/
│     │  ├─ phase_01_checkpoint.yaml
│     │  ├─ phase_02_checkpoint.yaml
│     │  └─ ...
│     │
│     └─ models/
│        ├─ crazyflie/
│        ├─ racing/
│        └─ ...
```

---

## ⚠️ WHAT NOT TO DO

```
┌────────────────────────────────────────────────┐
│           COMMON MISTAKES TO AVOID             │
└────────────────────────────────────────────────┘

❌ DON'T: Forget to update tracking files
   ✅ DO: Update PROGRESS_LOG.md and 
         PROJECT_STATE_TRACKER.md after
         EVERY session (even short ones)

❌ DON'T: Save tracking files in subdirectories
   ✅ DO: Keep all 6-7 tracking files in project
         ROOT directory (~/rl_mpc_drones/)

❌ DON'T: Assume AI assistant remembers from last time
   ✅ DO: Upload tracking files EVERY new AI assistant
         session to provide context

❌ DON'T: Write vague session notes
   Bad: "Worked on MPC"
   ✅ DO: Write specific notes
   Good: "Implemented MPC dynamics, tested hover,
         achieved 0.09m RMSE"

❌ DON'T: Skip git commits
   ✅ DO: Commit after every session with clear
         message: "Session X: [what you did]"

❌ DON'T: Work for days without updating tracker
   ✅ DO: Update tracking system after EVERY
         work session, even if just 1 hour

❌ DON'T: Forget to create checkpoints
   ✅ DO: Create checkpoint.yaml file after
         completing each phase

❌ DON'T: Trust your memory
   ✅ DO: Write everything down in tracking files
         - you WILL forget details!
```

---

## ✅ SUCCESS CHECKLIST

```
┌────────────────────────────────────────────────┐
│     "AM I USING THE SYSTEM CORRECTLY?"         │
└────────────────────────────────────────────────┘

Daily Checklist (After each session):
□ Updated PROGRESS_LOG.md with session entry
□ Updated PROJECT_STATE_TRACKER.md status
□ Git commit with clear message
□ Know what to do next session

Weekly Checklist:
□ Created weekly summary in PROGRESS_LOG.md
□ Reviewed overall progress vs target
□ All tracking files are up to date

Phase Completion Checklist:
□ Created checkpoint YAML file
□ Created phase summary in PROGRESS_LOG.md
□ Git tagged: phase-X-complete
□ Updated PROJECT_STATE_TRACKER.md to 100%

System Working Well When:
□ Can resume after 1 week break in <15 min
□ AI assistant understands context from files
□ Can find any past decision in <5 min
□ Never asking "what was I doing?"
□ Documentation overhead <15 min/session

If all checked: You're using it perfectly! 🎉
```

---

## 🎯 ONE-PAGE SUMMARY

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃           TRACKING SYSTEM SUMMARY            ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛

📁 FILES (Save in project root):
   1. NEW_SESSION_BRIEFING.md - Read first (60s)
   2. PROJECT_STATE_TRACKER.md - Update every session
   3. PROGRESS_LOG.md - Update every session
   4. SESSION_STARTER_CHECKLIST.md - Reference
   5. TRACKING_SYSTEM_GUIDE.md - How-to
   6. PROJECT_AT_A_GLANCE.md - Quick reference
   7. SETUP_AND_USAGE_GUIDE.md - Instructions

🔄 WORKFLOW:
   START → Read files (5m) → Work → Update files (15m)
   → Git commit → Repeat

🤖 ASSISTANT USAGE:
   Upload: NEW_SESSION_BRIEFING.md, 
           PROJECT_STATE_TRACKER.md,
           PROGRESS_LOG.md
   Ask: "Brief me on where we are"
   AI assistant provides full context in minutes

⚠️ CRITICAL:
   - Files are NOT automatic - YOU must update
   - Update after EVERY session
   - Save in PROJECT ROOT directory
   - Upload to AI assistant when restarting

✅ SUCCESS:
   - Resume after break in <15 min
   - Never confused about what to do
   - Complete project history preserved
```

---

**Print this guide and keep it visible!**

**Last Updated:** November 20, 2025
