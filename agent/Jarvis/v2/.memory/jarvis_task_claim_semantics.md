---
name: jarvis_task_claim_semantics
description: Who claims a create_task task, claim_task prerequisites, the one-active-task-per-executor
  rule, and owner-only completion responsibility.
type: project
---

Tasks are not auto-assigned; execution goes to whoever calls claim_task. Possible claimers: (1) the lead/assistant itself, (2) a teammate — auto-claimed when task_id is bound at spawn_teammate, or self-claimed later via claim_task if the teammate exists unbound, (3) a one-shot schedule_cron (recurring=false) timer that wakes the session to claim and execute. claim_task prerequisites: task is pending with owner=null, claimer has no in-progress task (one active task per executor at a time), and all blockedBy dependencies are completed. On claim: task → in_progress, owner set to claimer; complete_task requires caller == owner, i.e. whoever claims is responsible for closing. An unclaimed task stays pending forever.
