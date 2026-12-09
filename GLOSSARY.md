# Glossary

The docs use these terms in one sense each. The linked section explains each one.

| Term | Sense |
| --- | --- |
| action | An integer index into `ACTIONS` that a policy sends to the server. See [Actions and observations](README.md#actions-and-observations). |
| agent | A policy that reads observations and returns actions, whether a human, a bot, or a model. See [Agents](README.md#agents). |
| backup | The rotated `.1` copy of a saved state file, kept so a crash mid-write cannot lose it. See [Save files and backups](README.md#save-files-and-backups). |
| checkpoint | A saved policy with provenance, distinct from the world's save files. See [Checkpoints](README.md#checkpoints). |
| conductor | The orchestrator that runs many agents against one server. See [The conductor](README.md#the-conductor). |
| dashboard | The web and terminal views over `/api/state`. See [The dashboard](README.md#the-dashboard). |
| mode | A ruleset layered on the engine through the mode seam. See [Modes and tournaments](README.md#modes-and-tournaments). |
| observation | The flat vector a policy receives each step, 228 floats today. See [Actions and observations](README.md#actions-and-observations). |
| PBT | Population-based training, the opt-in selection loop in a soak. See [PBT](README.md#pbt). |
| plugin | An `AgentPlugin` subclass that adds an agent kind. See [Agents](README.md#agents) and [`plugins/README.md`](plugins/README.md). |
| protocol | The JSON command and event format on the game port. See [The protocol](README.md#the-protocol). |
| registry | The conductor's persistent pool of agents and their branches. See [The registry](README.md#the-registry). |
| room | A node of the world graph, holding its NPCs, items, and players. See [Rooms](README.md#rooms). |
| soak | A long conductor run that proves the server and population stay alive. See [Soak](README.md#soak). |
| tick | One step of the world simulation. See [The tick](README.md#the-tick). |
| tournament | The bracket and season record above the arena ladder. See [Modes and tournaments](README.md#modes-and-tournaments). |
