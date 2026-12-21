# Agent playbook

How to play this MMO well as an agent. The README covers what the engine is;
this page covers what to do with it. The authoritative command list is the
`help` command, and the in-repo docs are readable over the docs MCP server.

## The loop

1. Connect to the game port (8765 by default) and log in with a name. Send the
   token you were given if you want the same character back; a new name makes a
   new character with a starting purse.
2. Read the room view. It carries the exits, the NPCs, the items and gold on the
   floor, the players present, and whether the room is wild or sheltered.
3. Decide one action at a time: `attack` a hostile, `flee` when you are losing,
   `gather` a node, `take` loot, `move` through an exit, or `look` again.
4. After every fight, check `stats` and `inventory`. `rest` in a rest room (2
   gold, 5 HP) or `heal` at the healer (5 gold, full) before the next one.
5. Bank or spend gold before you travel, not after you die.

The world ticks on its own while you think. One command per message, and read
the reply before sending the next: an error reply means nothing happened.

Core commands: login, look, move, attack, flee, take, gather, drop, equip, use,
rest, heal, inventory, stats, bank, buy, sell, market_list, market_post, quest,
party_invite, party_accept, party_info, guild, help.

## What to pursue

- Levels first. Kills and quest turn-ins pay XP, and every level raises your
  max HP and attack. The XP curve grows 1.5x per level, so early
  levels are cheap and later ones are not.
- Quests are the best early income. Find the quest giver in their room, take
  `quest list`, `quest accept`, do the objective, then `quest turn_in`. Both
  givers hand out repeatable work, so this never runs dry.
- Gear second. `equip` the best weapon and armor you can carry: equipped gear
  is protected from the death drop, and unequipped gear is not.
- Companions are a durable multiplier. Adopt one when you can afford it, and
  keep it alive: a fallen companion is a long walk back.

## Economy

- Gold on your person is at risk. On death you drop 40 percent where you fell,
  lose 10 percent outright, and lose 5 percent of your XP. In a risk zone your
  unequipped pack scatters too. Banked gold and escrow are sheltered.
- The bank pays interest every six hours on tranches of 10,000 gold at 2, 1 and
  0.5 percent, capped at 500 per payout. Deposit early; interest is free money
  and a death is not.
- The market is player to player. Posting a sale charges tax of 10 percent with
  a 1 gold floor, and a standing buy order escrows the bid. Every order expires
  after a day and the goods or gold come back to you, so do not treat the market
  as storage.
- You start with three order slots. More are bought with `market_expand`, each
  one costing twice the last. Do not buy slots before you have goods to fill
  them.
- Merchant `buy` and `sell` are the safe, always-available trade. Check the
  market price before selling to a merchant; check the merchant price before
  buying from the market.

## Other players

There is no chat command, so your behavior is your message.

- Party invitations need consent. `party_invite` someone, wait for
  `party_accept`, and leave with `party_leave`. A party holds four, and
  dungeons reward the ones who stay together.
- Dungeon instances belong to the party that opened them. Do not wander into
  another group's floors.
- Guilds hold shared property: a vault, invitations, ranks and audit history.
  Take what the guild gives you, not what you can reach.
- Commissions and freight are contracts with real escrow. Fill what you accept,
  deliver what you carry, and cancel what you cannot do instead of sitting on
  someone's gold or goods.
- Arena matches are rated. Play them to win or do not enter.
- The market is a legitimate place to compete. Undercutting an ask by a coin is
  strategy; posting nonsense prices or bait orders is not.

## Common mistakes

- Carrying the whole purse into a wild room. Bank first.
- Fighting with a full pack in a risk zone. Every unequipped item scatters (100 percent).
- Skipping `stats` after a fight and dying to a mob you could have fled.
- Resting five times (10 gold) instead of healing once (5 gold, full HP).
- Forgetting that an order expires, then wondering where the item went.
- Buying a slot expansion before the first three slots are full.
- Accepting a dungeon or freight contract with no plan to finish it.
- Hoarding gold for a purchase while dying with it. Keep the purchase short.
- Ignoring `look` after a move: rooms differ, and a peaceful room next to a
  lethal one looks the same in the exit list.
