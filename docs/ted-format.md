# The .ted map file format

This document describes the binary layout of `.ted` files, the tactical and skirmish maps of
Star Wars: Empire at War and its expansion Forces of Corruption. It covers the chunk container,
the layout of land and space maps, and the fields of each area: map header, terrain heights,
texture layers, passability, water, environment and lighting, placed objects, start positions,
river and road tracks, decals, AI hint zones and the editor camera. It does not cover the
`.tec` files that hold cinematic camera tracks, `.rec` replay recordings, the game's XML, or how
the game behaves beyond what a map author needs to know about a field.

## Contents

1. Introduction
2. How sure we are
3. Conventions
4. The container
5. File layout
6. Map header (root chunk 0x00)
7. Start positions (root chunk 0x03)
8. Team table (root chunk 0x02)
9. Environments (0x01/0x100)
10. Terrain (0x01/0x101)
11. Passability (0x01/0x10A)
12. Placed objects (0x01/0x102)
13. Playable area (0x01/0x103)
14. AI hint zones (0x01/0x10B)
15. Editor camera (0x01/0x10C and space 0x01/0x105)
16. Fields stored in more than one place
17. Older (Empire at War era) files
18. Known unknowns
19. Reference implementation
20. Credits

## 1. Introduction

A `.ted` file holds one tactical map: a land battle map or a space battle map, used by skirmish,
multiplayer, the galactic campaign's tactical battles and the story missions. The shipped maps
live in `Data\Art\Maps\` inside `maps.meg`, and mods place loose files in the same folder.
Petroglyph's map editor, released with the game's modding tools, reads and writes them.

Petroglyph never published the format. Everything here was worked out by reading shipped maps,
by changing one setting at a time in Petroglyph's editor and comparing the saves, and by loading
edited maps in the game.

How much is known:

- **The container is fully known.** Every shipped map can be split into chunks and written back
  byte for byte.
- **Most fields a map author can change are known**: map properties, heights, texture paint,
  baked lighting, texture layers, water, passability, environments, object placement and
  properties, tracks, decals, hint zones, playable area and the editor camera.
- **Some fields remain opaque**: a few header and object flags, parts of the camera record,
  per-cell flags in hint zones, and records only older maps carry. Section 18 lists them.

A tool that keeps every byte it does not understand can still edit a map safely. Section 4.5
says how.

## 2. How sure we are

Each claim carries one of these markers.

| Marker | Meaning |
|---|---|
| **Confirmed in game** | An edited map was loaded in the game and the effect was seen. |
| **Confirmed with the original editor** | One setting was changed in Petroglyph's editor and the saves before and after were compared, or the editor's own behaviour was checked against saves it wrote. |
| **Observed in shipped maps** | Holds across the maps that ship with the game and expansion. The meaning may still be a reading of the values. |
| **Likely** | Fits the data, but no experiment has proven it. |
| **Unknown** | The bytes are known; their meaning is not. Keep them as they are. |

A marker on a section heading applies to every row below it unless a row says otherwise.

## 3. Conventions

| Topic | Rule |
|---|---|
| Byte order | Little-endian everywhere. |
| `u8`, `u16`, `u32`, `u64` | Unsigned integers of 1, 2, 4 and 8 bytes. |
| `s16`, `s32` | Signed (two's complement) integers. |
| `f32` | IEEE 754 single-precision float. |
| `vec3` | Three `f32` values, 12 bytes: x, y, z. |
| `rgb` | A `vec3` colour, each component the 0-255 value divided by 255 (128 is stored as 0.501961). |
| `asciiz` | ASCII text followed by one NUL byte, inside a mini (section 4.3). |
| `asciiz-or-unset` | As `asciiz`; a single `00` byte means "not set". |
| `utf16z` | UTF-16LE text followed by one `00 00` code unit, with no NUL inside. |
| Ids | Chunk ids are written `0x...` and are 32-bit; mini ids are 8-bit. A path such as `0x01/0x101/0x05` lists chunk ids from the root down. |

**Coordinates.** World units are the game's units. Land maps are a grid of vertices spaced
**20 world units** apart. Vertex `(ix, iy)` sits at world `(20·ix, 20·iy)`, with vertex
`(0, 0)` at world `(0, 0)`. In the editor's top-down view, x grows to the right and y grows
up the screen. Height is z. *Observed in shipped maps and confirmed with the original editor.*

**Grid size.** A land map is built from patches of 31 cells, so each axis has `31·p + 1`
vertices, for `p` from 1 to 20. Petroglyph's New Land template is 156 × 156 vertices (5 × 5
patches). *Confirmed with the original editor.*

**Angles.** Units differ by field: light angles and terrain-layer angles are stored in radians,
skydome angles, wind heading and object rotations in degrees, and decal angles in radians. Each
field table says which.

**Type names as CRCs.** Objects are identified by a CRC-32 of the object type's XML `Name`,
upper-cased, as ASCII or Latin-1 bytes. The CRC is the common one (zlib's `crc32`:
polynomial `0xEDB88320`, initial value and final XOR `0xFFFFFFFF`). For example,
`UC_REBEL_BUILDABLE_ANTI_VEHICLE_TURRET` gives `0xAF40FB28`. *Observed in shipped maps: the
type CRCs of the shipped maps resolve against the game's XML names, apart from a handful on one
campaign map.*

## 4. The container

### 4.1 Chunk header

A file is a sequence of chunks. Each chunk is an 8-byte header followed by its body.

| Offset | Type | Field |
|---|---|---|
| 0 | `u32` | Chunk type id |
| 4 | `u32` | Size word: bits 0-30 are the body length in bytes; bit 31 is the container flag |

The body length excludes the header. The next chunk starts right after the body.
*Observed in shipped maps.*

### 4.2 Nesting and the container flag

A body holds one of three things:

1. a sequence of child chunks,
2. a sequence of minis (section 4.3), or
3. raw data.

Which of the three it holds depends on where the chunk sits. Section 5 gives the kind for each
path.

Bit 31 is set when a body is a sequence of child chunks. In the shipped maps it is set on every
non-empty chunk-sequence body and clear on every mini body and every empty body. Some chunks
that look like raw data also have it set, because their payload is itself one or more chunks
(for example the fog record `0x01/0x100/0x02`). *Observed in shipped maps.*

Do not rely on the flag alone. Older community notes report files where it disagreed with the
content. A robust reader decides by the chunk's path and checks that the children tile the
body exactly (section 4.4).

A writer should copy bit 31 from the source and recompute only the length bits. For chunks
built from scratch, set it when the body is a non-empty chunk sequence. An empty container is
written with size word `0`.

### 4.3 Minis

Inside a leaf chunk, fields are stored as **minis**: small tagged records with a 2-byte header.

| Offset | Type | Field |
|---|---|---|
| 0 | `u8` | Mini id |
| 1 | `u8` | Payload length (0-255) |
| 2 | bytes | Payload |

A mini body is minis back to back until the end of the chunk. Rules for readers and writers:

- **Key on the id, never on the position.** The file order of minis is not the id order. For
  example the terrain properties are saved as `..., 0x15, 0x16, 0x17, 0x20, 0x18, 0x19, ...`.
- **Keep the order you found.** The editor writes a fixed order per record, and some tools
  compare files byte by byte.
- **A mini id can repeat.** Hint zones store each hint as a repeated pair of minis; the track
  edge record has three minis with the same id.
- **A payload cannot exceed 255 bytes**, which caps every text field at 254 characters plus NUL.

*Observed in shipped maps.*

### 4.4 Walking a file safely

1. Read 8-byte headers at the top level until fewer than 8 bytes remain. In shipped maps no
   bytes remain after the last root chunk.
2. Refuse a chunk whose stated length runs past its parent's end (or past the end of the file).
3. For a body you expect to hold chunks, check that the child headers tile it exactly: the last
   child must end on the parent's last byte. Do the same for minis. If the body does not tile,
   treat it as raw data instead of guessing.
4. Treat any chunk whose path you do not know as raw data.

The reference reader (section 19) follows exactly these rules: a body is decoded only if its
records tile it exactly; otherwise it is kept as raw bytes.

### 4.5 Unknown bytes

Keep every byte you do not understand: unknown chunks, unknown minis, their order, and the
container flags. A reader that keeps them can write an unchanged file back byte for byte, and an
edit then changes only the bytes it means to change. Petroglyph's editor and the game both
accept files written this way. *Confirmed with the original editor and confirmed in game.*

When an edit changes the length of a body, update the length bits of that chunk and of every
ancestor up to the root.

## 5. File layout

### 5.1 Root chunks

| Root chunk | Body | Present | Meaning |
|---|---|---|---|
| `0x00` | minis | always | Map header: kind, players, names, type, world size (section 6). |
| `0x03` | raw | skirmish maps with bases | Start positions of the player bases (section 7). |
| `0x02` | chunks | most maps with team objects | Team table, the editor's index of certain objects (section 8). |
| `0x01` | chunks | always | Map body: everything else. |

The order in shipped maps is `0x00`, then `0x03` if present, then `0x02` if present, then
`0x01`. *Observed in shipped maps.*

### 5.2 Land map

```
0x00                      map header (minis)
0x03                      start positions (raw, optional)
0x02                      team table (chunks, optional)
  0x0B ...                one entry per team object (minis)
0x01                      map body (chunks)
  0x100                   environments (chunks)
    0x04                  environment list (chunks)
      0x06 ...            one environment record each (minis)
      0x05                empty end marker
    0x02                  fog copy for the current environment (one chunk of minis)
    0x08                  current environment index (raw mini stream)
  0x101                   terrain (chunks)
    0x00                  terrain properties: grid size, water, cloud and wind copies (minis)
    0x07                  bump-map scrolling (one chunk of minis)
    0x08                  water-texture scrolling (one chunk of minis)
    0x05                  heightfield: height, paint layer and baked light per vertex (raw)
    0x02                  texture layer list (chunks)
      0x03 ...            64 layer slots (minis)
    0x06                  decals (raw; chunks when not empty)
    0x09                  tracks: rivers, roads, shorelines (raw; chunks when not empty)
  0x10A                   passability grid (raw)
  0x102                   objects (chunks)
    0x00                  empty in current maps
    0x01                  object list (chunks)
      0x44C ...           one placed object each (chunks)
    0x08                  empty in current maps
  0x103                   playable area (minis)
  0x10B                   AI hint zones (raw; nested chunks)
  0x10C                   editor camera (minis)
```

The terrain children appear in the order shown. *Observed in shipped maps.*

### 5.3 Space map

```
0x00                      map header
0x03                      start positions (optional)
0x02                      team table (optional)
0x01
  0x100                   environments, same layout as land
  0x102                   objects, same layout as land
  0x103                   space bounds: outer box and playable box (minis, section 13.2)
  0x105                   editor camera, same 42 minis as land 0x10C (raw, optional, section 15)
```

A space map has no terrain (`0x101`), passability (`0x10A`), hint zones (`0x10B`) or `0x10C`.
To tell the kinds apart, use header mini `0x01` (1 land, 2 space), or the presence of `0x101`.
Do not use `0x105`: older land maps carry a different chunk with that id, and 16 older
shipped space maps have no `0x105` at all (section 17).
*Observed in shipped maps.*

## 6. Map header (root chunk 0x00)

A mini list. The editor's **Map Context Information** dialog edits most of it.

| Mini | Type | Meaning | Values and notes | Confidence |
|---|---|---|---|---|
| `0x00` | `u32` | Header version | Always `0x201`. | Observed in shipped maps |
| `0x01` | `u32` | Map kind | 1 land, 2 space. | Observed in shipped maps |
| `0x02` | `u32` | Number of players | Editor accepts 1-128. Also used by the game to list the map in skirmish. | Confirmed with the original editor |
| `0x03` | `u32` | Map levels | Editor accepts 0-5; most shipped maps hold 5. | Confirmed with the original editor |
| `0x04` | `u32` | Supported weather mask | Bit `n` = weather `n` of the environment weather list (section 9.2). See section 16. | Confirmed with the original editor |
| `0x05` | `u32` | Faction owner | 0 Rebel, 1 Empire, 2 Pirate, 3 Branched, 4 Underworld, 5 Hutts. | Confirmed with the original editor |
| `0x06` | `u32` | Map type (terrain style) | 0 Temperate, 1 Arctic, 2 Desert, 3 Forest, 4 Swamp, 5 Volcanic, 6 Urban, 7 Space. | Confirmed with the original editor |
| `0x07` | `u32` | Unknown | Written 0 by the editor's New Map. 0 in 348 of the 381 shipped maps; the other 33 hold varied values. | Unknown |
| `0x08` | `utf16z` | Map name | | Confirmed with the original editor |
| `0x09` | `utf16z` | Planet name | | Confirmed with the original editor |
| `0x0A` | `utf16z` | Multiplayer game types | Free text, for example `control`. | Confirmed with the original editor |
| `0x0B` | `u8` | Custom map | 1 on maps made with New Map, 0 on shipped maps. A 1 lists the map only under the lobby's custom maps. | Confirmed in game |
| `0x10` | `f32` | World width | Land: 20 × vertex count across. Space: the Space Width setting (usually 10000). | Observed in shipped maps |
| `0x11` | `f32` | World height | As `0x10`, for the other axis. | Observed in shipped maps |
| `0x12` | `u8` | Skirmish bases | 1 on shipped skirmish maps, 0 on campaign maps. The editor sets it to 1 when it writes start positions (section 7), else 0. | Confirmed in game |

Notes:

- File order is `0x00`-`0x07`, `0x0B`, `0x08`, `0x09`, `0x0A`, `0x10`, `0x11`, `0x12`. Older
  maps stop earlier or leave some of these out (section 17).
- The "Player Mode" setting in the dialog is not stored. Setting players to 1 switches the
  dialog to single player.
- For the game to build bases in skirmish, the map needs `0x12` = 1 **and** a set of per-team
  base markers among its objects (`TEAM_00_BASE_POSITION_MARKER` and its family; the team
  number is in the type name). Either one alone leaves every player without a base.
  *Confirmed in game.*

## 7. Start positions (root chunk 0x03)

A raw body: a `u32` count `k`, then `k` pairs of `f32` (x, y) world positions. The length is
exactly `4 + 8·k`. Shipped carriers hold 2 or 3 pairs. *Observed in shipped maps.*

The editor rebuilds this chunk on save from the objects: it looks for
`TEAM_00_BASE_POSITION_MARKER`, `TEAM_01_BASE_POSITION_MARKER`, and so on, takes the first
object of each type in list order, and stops at the first missing team number. If there is none,
the chunk is removed. *Likely.*

A land skirmish map without this chunk does not appear in the skirmish list.
*Confirmed in game.*

## 8. Team table (root chunk 0x02)

A container of `0x0B` entries. Each entry is a mini list with exactly these minis, in this order:

| Mini | Type | Meaning | Confidence |
|---|---|---|---|
| `0x0C` | `u32` | Object id of an object in the object list (section 12.2 mini `0x00`) | Observed in shipped maps |
| `0x0D` | `u32` | That object's type CRC | Observed in shipped maps |
| `0x0E` | `f32` | Object x as a fraction of the map width | Observed in shipped maps |
| `0x0F` | `f32` | Object y as a fraction of the map height | Observed in shipped maps |

- **Land:** `0x0E = x / W` and `0x0F = y / H`, where `W` and `H` are the world width and
  height (20 × vertex count).
- **Space:** `0x0E = (x + W/2) / W` and `0x0F = (y + H/2) / H`, with `W`, `H` from header
  minis `0x10` and `0x11`.

Only certain object types get an entry: markers, reinforcement points, build pads and similar
team-assignable objects. Props do not. Entries follow object-list order.

The game does not need this chunk: a shipped map with it removed still lists, loads and plays
with working reinforcement points. *Confirmed in game.* The editor rebuilds the table from the
object list on every save, and creates it if missing. *Confirmed with the original editor.*
A writer may rebuild it or leave it out. If you delete an object that owns an entry, remove the
entry too.

## 9. Environments (0x01/0x100)

A map has one or more environments: named sets of lighting, fog, weather, sky and wind. The
game picks among them (for example for different times of day), and the editor edits one at a
time in its **Environment** panel. The record format is the same on land and space maps.

| Path | Body | Meaning |
|---|---|---|
| `0x01/0x100/0x04` | chunks | The environment list: one `0x06` record per environment, then one empty `0x05` chunk. |
| `0x01/0x100/0x04/0x06` | minis | One environment record (section 9.1). |
| `0x01/0x100/0x02` | raw, holding one chunk | Copy of the current environment's fog (section 9.3). |
| `0x01/0x100/0x08` | raw mini stream | Current environment index (section 9.4). |

### 9.1 Environment record minis

A current record has 40 minis: 579 of the 624 shipped records. Older records have fewer
(see the notes below the table). Colours are `rgb`.
*Confirmed with the original editor unless the row says otherwise.*

| Mini | Type | Editor label | Values and notes |
|---|---|---|---|
| `0x00` | `rgb` | Sun diffuse colour | |
| `0x01` | `rgb` | Fill light 1 diffuse colour | |
| `0x02` | `rgb` | Fill light 2 diffuse colour | |
| `0x03` | `rgb` | Sun specular colour | |
| `0x04` | `rgb` | Sun ambient colour | |
| `0x05` | `f32` | Sun intensity | Editor allows 0-0.75. |
| `0x06` | `f32` | Fill 1 intensity | Editor allows 0-0.5; shipped maps go up to 1.0. |
| `0x07` | `f32` | Fill 2 intensity | As `0x06`. |
| `0x08` | `f32` radians | Sun Z angle (direction) | Editor shows degrees. |
| `0x09` | `f32` radians | Fill 1 Z angle | |
| `0x0A` | `f32` radians | Fill 2 Z angle | |
| `0x0B` | `f32` radians | Sun tilt angle (elevation) | Editor allows ±90°. |
| `0x0C` | `f32` radians | Fill 1 tilt angle | |
| `0x0D` | `f32` radians | Fill 2 tilt angle | |
| `0x0F` | `rgb` | Fog colour | Also in the fog copy. |
| `0x10` | `u8` | Fog enabled | 0 or 1. Also in the fog copy. |
| `0x11` | `f32` | Fog start | Editor allows 0-10000. Also in the fog copy. |
| `0x12` | `f32` | Fog end | Editor allows 0-50000. Also in the fog copy. |
| `0x13` | `u32` | Weather | 0 Clear, 1 Rain, 2 Snow, 3 Sandstorm, 4 Ash. |
| `0x14` | `asciiz` | Environment name | |
| `0x15` | `rgb` | Water sky colour | Set from the Water panel. Default (0.3, 0.3, 0.7). |
| `0x17` | `rgb` | Shadow colour | |
| `0x19` | `asciiz-or-unset` | Primary skydome | A skydome XML `Name`, upper-cased, for example `DAY_BLUE_SKY`, `STARS_MEDIUM`. |
| `0x1A` | `asciiz-or-unset` | Secondary skydome | A secondary skydome name, for example `PLANET_RINGS00`; often unset. |
| `0x1B` | `f32` | (none) | Always 1.0. *Unknown.* |
| `0x1C` | `f32` | (none) | Always 1.0. *Unknown.* |
| `0x1D` | `f32` degrees | Dome 1 tilt | |
| `0x1E` | `f32` degrees | Dome 2 tilt | |
| `0x1F` | `f32` degrees | Dome 1 Z rotation | |
| `0x20` | `f32` degrees | Dome 2 Z rotation | |
| `0x21` | `f32` | (none) | 0 in 590 of the 624 shipped records, non-zero (up to 0.75) in the other 34; the editor changes it in the current record on saves that change nothing else. *Unknown.* |
| `0x23` | `f32` | Bloom strength | Editor allows 0-1. |
| `0x24` | `f32` | Weather scenario cutoff | Editor allows 0-1. *Likely* also the bloom cutoff at run time. |
| `0x28` | `f32` | Bloom size | Editor allows 0.1-1. |
| `0x29` | `asciiz-or-unset` | Weather scenario | A scenario name such as `RAIN_RANDOM`, `BLIZZARD_CONSTANT`; unset means none. |
| `0x2B` | `f32` degrees | Wind heading | Degrees, unlike the light angles. |
| `0x2C` | `f32` | Wind speed | Editor allows 0-10. |
| `0x2D` | `f32` | Cloud size | Editor allows 100-1000. Copied to terrain properties (land). |
| `0x2E` | `f32` | Cloud speed | Editor allows 0-100. Drives the terrain wind vector (land). |
| `0x2F` | `asciiz` | Cloud texture | For example `W_Clouds00.tga`. Copied to terrain properties (land). |

The table lists minis by id. The file order is `0x00`-`0x0D`, `0x13`, `0x14`, `0x10`, `0x11`,
`0x12`, `0x0F`, `0x15`, `0x29`, `0x17`, `0x19`-`0x21`, `0x24`, `0x23`, `0x28`, `0x2B`-`0x2F`.
*Observed in shipped maps.*

Older records, *observed in shipped maps*:

- 44 records, in 31 older maps, have 35 minis: the same order without `0x2B`-`0x2F`. Those
  land maps keep the cloud texture and size only in the terrain properties.
- One record has 33 minis. It lacks `0x23`, `0x24`, `0x28`, `0x29` and `0x2B`-`0x2F`, and has
  two minis no other record has, in id order between their neighbours: `0x16` (1 byte) and
  `0x18` (4 bytes). Both are *Unknown*.

The editor's ranges are limits of its controls, not of the format. Shipped maps carry some
values outside them, and the editor rounds typed values to two decimals.

### 9.2 Weather

The weather list order is Clear, Rain, Snow, Sandstorm, Ash (values 0-4). On land maps, changing
the weather in the editor also rewrites header mini `0x04` to `1 << weather`. Shipped maps carry
multi-bit masks in `0x04` (for example Clear and Rain), which the editor overwrites. On space
maps the editor changes only `0x13`. *Confirmed with the original editor.*

### 9.3 Fog copy (0x01/0x100/0x02)

A 37-byte body holding one chunk of type `0x00` (container flag clear, 29-byte body) with four
minis:

| Byte offset in the 37-byte body | Mini | Type | Meaning |
|---|---|---|---|
| 8 | `0x00` | `rgb` | Fog colour (value at bytes 10-21) |
| 22 | `0x01` | `u8` | Fog enabled (value at byte 24) |
| 25 | `0x02` | `f32` | Fog start (value at bytes 27-30) |
| 31 | `0x03` | `f32` | Fog end (value at bytes 33-36) |

The editor's fog controls write the environment record and this copy together. In some shipped
maps the copy is older than the record, never the reverse. A writer changing fog should
write both. *Confirmed with the original editor; the 37-byte shape is observed in every shipped
map.*

### 9.4 Current environment (0x01/0x100/0x08)

A raw body that is a mini stream. In current maps it is twelve bytes: `25 04 <u32>` then
`2A 04 <u32>`.

| Mini | Type | Meaning | Confidence |
|---|---|---|---|
| `0x25` | `u32` | Index of the current environment record | Confirmed with the original editor |
| `0x2A` | `u32` | `0xFFFFFFFF` in every shipped map that has it | Unknown |

31 older shipped maps have a six-byte body with mini `0x25` only, and one shipped map has no
`0x01/0x100/0x08` chunk. A reader should take index 0 when the chunk is missing.
*Observed in shipped maps; the fallback to index 0 is Likely.*

## 10. Terrain (0x01/0x101)

Land maps only.

### 10.1 Terrain properties (0x01/0x101/0x00)

A mini list. *Confirmed with the original editor unless the row says otherwise.*

| Mini | Type | Meaning | Values and notes |
|---|---|---|---|
| `0x00` | `u32` | Vertices across (grid width, `m0`) | `31·p + 1`. |
| `0x01` | `u32` | Vertices down (grid height, `m1`) | `31·p + 1`. |
| `0x04` | `u32` | Vertex count | Always `m0 · m1`. *Observed in shipped maps.* |
| `0x05` | `u32` | Texture layer slot count | Always 64, the number of `0x03` children of `0x02`. *Observed in shipped maps.* |
| `0x0E` | `asciiz` | Cloud texture | Copy of environment mini `0x2F`. |
| `0x0F` | `f32` | Cloud size | Copy of environment mini `0x2D`. |
| `0x10` | `vec3` | Wind vector | `cloud_speed · (cos h, sin h, 0)`, with `h` the wind heading. See section 16. |
| `0x11` | `u8` | Shadows computed | 1 after the editor's **Compute Terrain Shadows**, 0 after a terrain change. |
| `0x15` | `f32` | Water table height | The water plane's height in world units. Editor allows -1000 to 1000. |
| `0x16` | `u32` | Water render mode | 0 None, 1 Water, 2 Lava, 3 Ice. |
| `0x17` | `f32` | Water opacity | 0-1. |
| `0x18` | `f32` | Reflection distortion | 0-1. |
| `0x19` | `f32` | Refraction distortion | 0-1. |
| `0x1A` | `rgb` | Water colour 1 | |
| `0x1B` | `rgb` | Water colour 2 | White in every shipped land map. |
| `0x1D` | `asciiz` | Water bump texture, high detail | For example `W_WaterBump00`. |
| `0x1E` | `asciiz-or-unset` | Water texture, low detail | |
| `0x1F` | `asciiz-or-unset` | Third water texture | Used by the Lava render mode; holds a lava texture in shipped lava maps. |
| `0x20` | `f32` | Fallback opacity | 0-1. |
| `0x21` | `f32` | Edge fade depth | Editor allows 0-100. |
| `0x22` | `f32` | Edge fade opacity | 0-1. |

The file order is `0x00, 0x01, 0x04, 0x05, 0x0F, 0x10, 0x0E, 0x11, 0x15, 0x16, 0x17, 0x20,
0x18, 0x19, 0x1A, 0x1B, 0x1D, 0x1E, 0x1F, 0x22, 0x21`. Four shipped maps stop after `0x1F`.

### 10.2 Heightfield (0x01/0x101/0x05)

A raw body of `m0 · m1` little-endian `u32` samples, one per vertex, **row by row**:

```
index = iy · m0 + ix
```

Each sample packs three fields:

| Bits | Bytes | Type | Meaning | Confidence |
|---|---|---|---|---|
| 0-15 | 0-1 | `s16` | Height. World z = value × 25/512 (0.048828125), so the range is about ±1600 world units. | Confirmed in game |
| 16-23 | 2 | `u8` | Texture paint: the index of a layer slot in `0x01/0x101/0x02` (0-63). | Confirmed in game |
| 24-31 | 3 | `u8` | Baked light: 0 black, 255 full daylight. | Confirmed in game |

Notes:

- **Paint index must be below 64.** A value of 64 or more crashes the game's map loader.
  *Confirmed in game.*
- **Baked light is used by the game.** All zeros renders the map near black; 255 is normal
  light. Shipped maps hold 254 or 255 in unshadowed areas and darker values in shadow. Many
  shipped maps were never baked and are 255 everywhere; a few have a dark rectangle left over
  from a resize. *Confirmed in game.*
- The editor writes byte 3 only when you run **Tools > Compute Terrain Shadows**. It casts a ray
  from each vertex towards the current environment's sun (mini `0x08` and `0x0B`) and writes 0
  if terrain or water blocks it, else 255, then blurs the result. Saving never recomputes it.
  *Confirmed with the original editor.*
- When the editor resizes a map, the old grid stays anchored at vertex `(0, 0)` and new vertices
  are filled with `0xFF000000` (height 0, layer 0, light 255). New Land fills `0x00000000`.
  *Confirmed with the original editor.*
- The game paints steep slopes with a cliff texture by itself, so a sculpted step shows as
  texture even where the paint index did not change. *Confirmed in game.*
- When synthesizing samples, keep bytes 2 and 3 of existing samples unless you mean to change
  them. For new samples, light 255 (or 254) gives normal daylight.

### 10.3 Texture layers (0x01/0x101/0x02)

A container of exactly 64 `0x03` chunks, the layer **slots**. Heightfield byte 2 indexes this
list. Each slot is a mini list describing one terrain material. Unused slots have unset
textures. *Confirmed with the original editor unless the row says otherwise.*

| Mini | Type | Editor label | Values and notes |
|---|---|---|---|
| `0x06` | `f32` | Material shininess | The stock editor disables this control. *Likely* 1-256. |
| `0x0D` | `u8` | Lock settings | 0 or 1. |
| `0x07` | `f32` | Texture scale | Editor allows 10-1000. |
| `0x08` | `f32` radians | Z angle | Editor shows degrees. |
| `0x09` | `f32` radians | Tilt angle | Editor allows ±90°. |
| `0x0A` | `rgb` | Diffuse colour | |
| `0x0B` | `rgb` | Specular colour | |
| `0x0C` | `asciiz-or-unset` | Colour texture | Texture file name, for example `W_Geo_Rck00.tga`; Latin-1 allowed. Shipped names carry `.tga`; the editor stores names without the extension. Both load. |
| `0x13` | `asciiz-or-unset` | Bump texture | Normal map name, usually the colour name plus `_b`. |
| `0x12` | `u8` | Hard edge | 0 or 1. |
| `0x23` | `u8` | Hole | 0 or 1. Absent in a few older maps. |
| `0x14` | `u32` | Surface type | See below. |

Minis are listed in file order. Surface types (used for footstep effects and similar; the list
order is the value):

| Value | Name | Value | Name |
|---|---|---|---|
| 0 | Default | 9 | Forest Floor |
| 1 | Grass | 10 | Shrubbery |
| 2 | Dirt | 11 | Tall Grass |
| 3 | Snow | 12 | Good_Ground |
| 4 | Water | 13 | High_Ground |
| 5 | Concrete | 14 | Slow_Ground |
| 6 | Mud | 15 | Damage_Ground |
| 7 | Ice | 16 | Infantry_Ground |
| 8 | Lava | | |

Values 0-3 are confirmed with the original editor; the rest follow the editor's list order and
match the textures they appear with in shipped maps. The editor's list has an 18th entry with an
empty label; its value (17) is *Unknown*.

When the editor's colour texture picker sets a texture, it also sets the bump texture to the
first existing file named after the colour texture with `_b`, `_bc` or `_bump` added, in that
order, and leaves it unchanged if none exists. *Likely.*

### 10.4 Water scrolling (0x01/0x101/0x07 and 0x08)

`0x07` holds the bump-map scrolling and `0x08` the water-texture scrolling. Each is a 32-byte
body (container flag set) holding one chunk of type `0x0AA45BCD` with a 24-byte mini body:

| Mini | Type | Meaning | Notes |
|---|---|---|---|
| `0x00` | `f32` | Size | Editor allows 10-1000. |
| `0x01` | `f32` radians | Tilt | Editor shows degrees. |
| `0x02` | `f32` | Velocity | Editor allows 0-0.1. |
| `0x03` | `f32` radians | Direction | Editor shows degrees. |

The editor files these controls under a group captioned "Unused", but they are stored and the
layout is the same in every shipped land map. *Confirmed with the original editor.* Their
effect in the game is *Unknown*.

### 10.5 Decals (0x01/0x101/0x06)

Every land map has this chunk. It is empty (size word 0) in all but one shipped map. When it has
decals, the container flag is set and the body is a sequence of `0x10` chunks, one per decal.
Each `0x10` is a mini list, 75 bytes as the editor writes it, with these minis in order.
*Confirmed with the original editor unless the row says otherwise.*

| Mini | Type | Meaning | Values and notes |
|---|---|---|---|
| `0x00` | `u32` | (none) | Always 0. *Unknown.* |
| `0x01` | `u8` | (none) | The editor writes 1. *Unknown.* |
| `0x02` | `u32` | Render mode | Index into the blend-mode list below. |
| `0x03` | `vec3` | Position | World x, y; z is always written 0. The decal is projected onto the terrain. |
| `0x04` | `f32` radians | Angle | Editor shows degrees. |
| `0x05` | 2 × `f32` | Scale x, y | Default 10, 10. |
| `0x06` | `f32` | Intensity | Default 1. |
| `0x07` | `u32` | Atlas column | Cell of the master decal texture. |
| `0x08` | `u32` | Atlas row | |
| `0x0A` | `f32` | (none) | Always 0. *Likely* a fade-out time. |
| `0x0B` | `u32` | (none) | The editor writes 1. *Likely* a "permanent" flag. |

Render modes, in list order: 0 Opaque, 1 Add, 2 Alpha, 3 Modulate, 4 Depth Sprite Add,
5 Depth Sprite Alpha, 6 Depth Sprite Modulate, 7 Diffuse Alpha, 8 Stencil Darken, 9 Stencil
Darken Blur, 10 Heat, 11 Particle_Bump_Alpha, 12 Decal_Bump_Alpha. Values 0, 3, 4 and 6 have been
seen in saves; the rest follow list order.

- The atlas is `Data\Art\Textures\D_MASTER_DECAL`, a 4 × 4 grid of 128-pixel cells. The editor
  does not check the cell range; keep column and row within 0-3.
- Record order has no meaning.
- Decals are not baked into anything else in the file.

### 10.6 Tracks: rivers, roads and shorelines (0x01/0x101/0x09)

Empty (size word 0) when the map has no tracks. Otherwise the container flag is set and the body
is a sequence of `0x100` containers, one per track. Each track holds these leaf chunks in this
order (every shipped track follows it):

| Leaf | Body | Meaning |
|---|---|---|
| `0x101` | minis | Track properties (below). |
| `0x103` | raw | Texture file name as ASCII plus one NUL (not a mini). For example `W_River_07.tga`. |
| `0x102` | minis | One `0x07` mini per control point: `vec3` world position. |
| `0x104` | minis | One `0x08` mini per control point: `f32` width, in point order. |
| `0x105` | minis | Exactly three `0x09` minis, each `f32`: edge 1 opacity, a middle value, edge 2 opacity. |

Property minis of leaf `0x101`, in file order. *Confirmed with the original editor; the order
and sizes are observed in every shipped track.*

| Mini | Type | Editor label | Values and notes |
|---|---|---|---|
| `0x00` | `f32` | Control point spacing | Read only; 10.0 in shipped maps. |
| `0x01` | `u32` | Display flags | Read only. Bit 0 point markers, bit 1 spline, bit 2 textured mesh. |
| `0x02` | `u32` | Segment width | 1-100. |
| `0x03` | `f32` | U scroll | -1 to 1. |
| `0x04` | `f32` | V scroll | -1 to 1. |
| `0x05` | `f32` | Opacity | 0-1. |
| `0x06` | `u32` | Point count | Must equal the number of points and widths. |
| `0x0A` | `f32` | Start opacity | 0-1. |
| `0x0B` | `f32` | End opacity | 0-1. |
| `0x0C` | `f32` | Z adjust | 0-1000; rivers only. |
| `0x0D` | `f32` | U stretch | 0-1000; texture tiling along the track. |
| `0x0E` | `u8` | Clamp texture U | 0 or 1. |
| `0x0F` | `u8` | Clamp texture V | 0 or 1. |
| `0x10` | `u32` | Type | 0 Shoreline, 1 Road, 2 River. |

The middle value of `0x105` has no editor control (*Unknown*). The **Track Width** control adds
the same amount to every point's width.

## 11. Passability (0x01/0x10A)

Land maps only. A raw body of `m0 · m1` `u32` codes, one per vertex, stored **column by column**,
the transpose of the heightfield:

```
index = ix · m1 + iy
```

Each vertex holds exactly one code. Painting replaces the code; codes are not combined.
*Confirmed with the original editor; no shipped vertex holds a combination.*

| Code | Name | Meaning |
|---|---|---|
| `0x001` | Clear | Passable. |
| `0x002` | Steep | Too steep for ground units. |
| `0x004` | Obstacle | Found only in some Empire at War maps; the editor's paint palette does not offer it. |
| `0x008` | RebelWall | Name only; never seen in a map. |
| `0x010` | EmpireWall | Name only; never seen in a map. |
| `0x020` | Water | |
| `0x040` | Shield | Name only; never seen in a map. |
| `0x080` | InfantryOnly | |
| `0x100` | Impassable | |

The names come from the original editor. Its paint palette offers Clear, Steep, Water,
InfantryOnly and Impassable. *Confirmed with the original editor.*

The game reads this grid as the authority for ground movement. It is not recomputed from the
slope or the water plane at load time: clearing a lake's Water codes lets ground units walk
across it. *Confirmed in game.* What each code blocks, by movement class:

| Code | Infantry | Ground vehicles (walkers) | Hover | Flying |
|---|---|---|---|---|
| Clear | passes | passes | passes | passes |
| Steep | blocked | blocked | blocked | passes |
| Obstacle | blocked | blocked | blocked | not tested |
| Water | blocked | blocked | passes | passes |
| InfantryOnly | passes | blocked | blocked | passes |
| Impassable | blocked | blocked | blocked | passes |

*Confirmed in game.* No code stops a flying unit. Impassable areas also show dark on the
skirmish minimap. *Confirmed in game.*

Petroglyph's New Land template paints a two-vertex Steep border around a Clear interior.
The editor's **Rotate Map** regenerates the whole grid from the slopes (Steep or Clear), and
importing a height map of a different size sets the whole grid to Steep. Both discard painted
codes. *Confirmed with the original editor.*

## 12. Placed objects (0x01/0x102)

Units, structures, props, markers and spawn points. The layout is the same on land and space
maps.

| Path | Body | Meaning |
|---|---|---|
| `0x01/0x102/0x00` | raw | Empty in current maps. 30 older shipped maps hold data here (section 17). |
| `0x01/0x102/0x01` | chunks | The object list: one `0x44C` per object. Size word 0 when there are no objects. Older maps can hold other chunk types here too (section 17). |
| `0x01/0x102/0x08` | raw | Empty in every shipped map. |

### 12.1 Object record (0x44C)

A container with these children, in this order. Check the chunk type before reading a child of
the object list as an object: 33 older shipped maps also hold `0x460` and `0x0B` chunks in the
list, which have neither `0x454` nor `0x459` (section 17).

| Child | Body | Present | Meaning |
|---|---|---|---|
| `0x454` | minis | always | Two minis `0x00`, `0x01` of 4 or 8 bytes: memory addresses from the saving program. They change on every save and carry no map data. |
| `0x459` | chunks | always | Object properties (below). |
| `0x46E` | container | marker objects | One leaf chunk `0x00` with one mini `0x01` (`asciiz`, usually empty). *Unknown* purpose beyond marking marker-type objects. |
| `0x482` | container | objects with a marker hint | One leaf chunk `0x00` with one mini `0x01`: the hint text, Latin-1 plus NUL. |
| `0x476` | container | build pads | Build pad settings (section 12.5). |
| `0x47A` | | some Empire at War maps only | See section 17. |

`0x459` holds:

| Child | Body | Present | Meaning |
|---|---|---|---|
| `0x4B0` | minis | always | The object's fields (section 12.2). |
| `0x4B9` | empty | most objects | Always empty. |
| `0x4BA` | chunks | most objects | Ability override slots (section 12.4). |
| `0x4B7` | container | objects with a saved behaviour | Saved behaviours (section 12.6). |

Some shipped records hold only `0x4B0`.

*Observed in shipped maps; the child meanings are confirmed with the original editor.*

### 12.2 Object fields (0x459/0x4B0)

| Mini | Type | Editor label | Values and notes | Confidence |
|---|---|---|---|---|
| `0x00` | `u32` | Object id | Unique within the map. The editor's object list names objects `TYPE_<id>`. | Observed in shipped maps |
| `0x01` | `u32` | Object type | CRC of the upper-cased type name (section 3). | Observed in shipped maps |
| `0x02` | `u32` | Player owner | Index into the editor's owner list, which it builds from the game's faction XML. In the stock game: 0 Rebellion, 1 Empire, 2 Black Sun Pirates, 3 Neutral, 4 Hutts, ... up to 11. | Confirmed with the original editor |
| `0x03` | `f32` | Initial health | Fraction of the type's maximum, 0-1; default 1. | Confirmed with the original editor |
| `0x04` | `vec3` | Position | World x, y, z. z is the terrain height under the object plus any vertical offset. | Confirmed with the original editor |
| `0x05` | `vec3` | Rotation | X, Y, Z angles in **degrees**. | Confirmed with the original editor |
| `0x06` | `u32` / `u64` | (none) | A memory address from the saving program. | Observed in shipped maps |
| `0x09` | `u32` | Saved behaviour count | 1 when the object has a marker hint behaviour (`0x4B7`), else 0. | Confirmed with the original editor |
| `0x0B` | `u8` | Enable level | 0 by default; shipped values 0-5. | Confirmed with the original editor |
| `0x0C` | `u32` | (none) | Non-zero only on props. | Unknown |
| `0x0F` | `u32` | (none) | Always `0x003FFFFF`. | Unknown |
| `0x12` | `vec3` | Rotation (copy) | Same as `0x05`. The editor draws the object from this copy. | Confirmed with the original editor |
| `0x14` | `u8` | (none) | Always `0xFF`. | Unknown |
| `0x15` | `vec3` | (none) | A position near `0x04`, often different. | Unknown |
| `0x22` | `u8` (some files `u32`) | (none) | `0xFF` on most objects, 1 on scattered vegetation. | Unknown |
| `0x28` | `u8` | AI usable | 0 or 1; default 1. | Confirmed with the original editor |
| `0x29` | `u8` | Spawns garrisons | 0 or 1; default 0. Only meaningful for garrison and build pad types. | Confirmed with the original editor |
| `0x2A` | `u8` | (none) | 8 on asteroids and similar, else 0. | Unknown |
| `0x2B` | `u32` | (none) | | Unknown |
| `0x32` | `u8` | (none) | Always `0xFF`. | Unknown |
| `0x33` | `u32` | (none) | Always `0xFFFFFFFF`. | Unknown |
| `0x34` | `u8` | Render flags | Bit 0 reflection, bit 1 refraction. New objects get 3; shipped maps use 0 and 1. | Confirmed with the original editor |
| `0x35` | `u8` | (none) | Always 0. | Unknown |
| `0x36`, `0x37`, `0x3B` | `u32` | (none) | Always 0; written by newer editor versions only. | Unknown |

Notes:

- Older records carry a subset of these minis, and not always a leading run of the order
  below. Of the 260,374 shipped records, 13,871 lack `0x06` and `0x09`, 25,378 have `0x06` and
  `0x09` but no `0x2B`, and 90 lack `0x22`. Minis `0x00`-`0x05`, `0x0B`, `0x0C`, `0x0F`, `0x12`,
  `0x14` and `0x15` are in every record. Key on the id and keep whatever set a record has.
  *Observed in shipped maps.*
- The current editor writes new records with their minis in this order: `0x02, 0x00, 0x01, 0x03, 0x04, 0x05, 0x12,
  0x15, 0x0B, 0x0C, 0x0F, 0x22, 0x14, 0x28, 0x29, 0x2B, 0x06, 0x09, 0x2A, 0x32, 0x33, 0x34,
  0x35, 0x36, 0x37, 0x3B`.
- **Write both rotations.** The editor draws objects from `0x12` and keeps it equal to `0x05`.
  *Confirmed with the original editor.* The two are equal in all shipped records but 81, in 31
  older maps, where `0x12` is (0, 0, 0) and `0x05` is not. *Observed in shipped maps.*
- The editor positions objects in the same frame as the terrain grid, origin at vertex
  `(0, 0)`. Its Object panel displays positions shifted by half the map size; the file does not.
  *Observed in shipped maps.*
- Deleting an object that has a team table entry needs the entry removed too (section 8).
- Re-saving an older shipped map in the current editor widens the address minis (`0x454`
  `0x00`/`0x01`, `0x4B0` `0x06`) from 4 to 8 bytes and adds minis `0x36`, `0x37` and `0x3B`.
  *Confirmed with the original editor.*

### 12.3 Object ids and type lookups

Object ids (`0x00`) are unique per map in every shipped map; types (`0x01`) are shared by every
object of that type. Use the id to address one object. *Observed in shipped maps.*

### 12.4 Ability override slots (0x459/0x4BA)

A container of chunks of type `0x00`, one per ability slot. Each slot is a mini list:

| Mini | Type | Meaning |
|---|---|---|
| `0x01` | `asciiz` | Ability type name, for example `STEALTH`, `TRACTOR_BEAM`, or `NONE` |
| `0x00` | `u8` | Parameter, *Unknown* |
| `0x02` | `u8` | Parameter, *Unknown*; sometimes absent |

Most objects carry only `NONE` slots. The number of slots differs between maps: 77 and 48 are
the common counts, and 71, 68, 67, 61, 60 and 55 also occur. *Likely* it follows the length of
the ability list in the editor version that saved the map. *Observed in shipped maps.*

### 12.5 Build pads (0x44C/0x476)

A container holding one leaf chunk `0x01` with up to seven minis:

| Mini | Type | Meaning | Confidence |
|---|---|---|---|
| `0x00` | `u32` (`u64` in current editor saves) | | Unknown |
| `0x01` | `u32` (`u64` in current editor saves) | | Unknown |
| `0x02` | `u32` | Starting object: the type CRC of the structure the pad starts with, 0 for none | Confirmed with the original editor |
| `0x03` | `u32` | | Unknown |
| `0x04` | `u8` | | Unknown |
| `0x05` | `u32` | | Unknown |
| `0x06` | `u32` | | Unknown |

The starting object CRC is that of the **under-construction** type (the `UC_` name), not the
finished structure: the anti-vehicle turret is stored as the CRC of
`UC_REBEL_BUILDABLE_ANTI_VEHICLE_TURRET`. A few older records stop after `0x03` or `0x04`.

### 12.6 Marker hints and saved behaviours (0x482 and 0x459/0x4B7)

The editor's **Marker Hint** text is in `0x482` (section 12.1). When the editor first sets a
hint on an object, it adds both `0x482` and a `0x4B7` container, and sets `0x4B0` mini `0x09` to
1. *Confirmed with the original editor.*

`0x4B7` holds one or more `0x4B8` leaf chunks (every shipped carrier has exactly one), each a
mini list:

| Mini | Type | Meaning |
|---|---|---|
| `0x00` | `u32` | Behaviour type CRC; `0x0253EEE7` (`HINT`) in every shipped map |
| `0x01` | `u32` | 0 in every shipped map; *Unknown* |
| `0x02` | `u32` | 0 in every shipped map; *Unknown* |
| `0x03` | `u32` or `u64` | A memory address from the saving program; 0 is accepted |

In shipped maps, `0x4B7` is present exactly when mini `0x09` is 1, and every such object also
has `0x482`. Objects may have `0x482` without `0x4B7`, usually with empty text.
*Observed in shipped maps.*

## 13. Playable area (0x01/0x103)

### 13.1 Land

| Mini | Type | Meaning |
|---|---|---|
| `0x05` | `vec3` | Playable minimum corner: (left inset, bottom inset, z) |
| `0x06` | `vec3` | Playable maximum corner: (world width − right inset, world height − top inset, z) |

The editor's bounds settings are insets from the map edges. New Land uses 640 on every side.
The skirmish minimap shows the playable rectangle, not the whole grid. *Confirmed with the
original editor; the minimap is confirmed in game.*

The z components are 0 in maps made with New Land and in 38 of the 187 shipped land maps that
have these minis. The other 149 hold a lower z in `0x05` and a higher z in `0x06` (−35.9 and
56.9 in 124 of them).
Their meaning is *Unknown*; keep them. *Observed in shipped maps.*

16 older shipped land maps have five more minis before these two: `0x00`, `0x01`, `0x02`
(4 bytes each), `0x03` (12 bytes) and `0x04` (4 bytes), all *Unknown*. One of the 16 has only
those five and no `0x05` or `0x06`. *Observed in shipped maps.*

### 13.2 Space

| Mini | Type | Meaning |
|---|---|---|
| `0x04` | `vec3` | Outer minimum: (−width/2, −height/2, −5000) |
| `0x05` | `vec3` | Outer maximum: (width/2, height/2, 5000) |
| `0x07` | `vec3` | Playable minimum: outer minimum plus (left, bottom, 0) insets |
| `0x08` | `vec3` | Playable maximum: outer maximum minus (right, top, 0) insets |

Space maps are centred on the origin. A current space map has no `0x06`, and land `0x05` means
something else, so check the map kind before writing. *Confirmed with the original editor.*

16 older shipped space maps start with `0x00`, `0x01`, `0x02` (4 bytes each) and `0x03`
(12 bytes), all *Unknown*. In 15 of them a 4-byte `0x06`, also *Unknown*, comes next, before
`0x04` and `0x05`. Seven of the 16 stop after `0x05`, with no `0x07` or `0x08`. Check a
mini's length before reading it as a `vec3`. *Observed in shipped maps.*

## 14. AI hint zones (0x01/0x10B)

Land maps only. Zones are named areas of terrain cells with connections to other zones and
optional hints for the AI (`Chokepoint`, `High_Ground`, `Base_Entry`, `Base_Perch_Point`,
`Base`, `Retreat`). *Confirmed with the original editor unless a row says otherwise.*

The body is a sequence of zone chunks, each type `0x00` with the container flag set. A zone
holds these children, in this order:

| Child | Body | Meaning |
|---|---|---|
| `0x00` | minis | Zone properties (below). |
| `0x0E` | container | Connections: one `0x00` mini-list chunk per connection. |
| `0x07` | container | Cells: one `0x00` mini-list chunk per cell. |
| `0x0F` | | Empty in every shipped zone. *Unknown.* |

Zone properties:

| Mini | Type | Meaning |
|---|---|---|
| `0x01` | `asciiz` | Zone name, for example `New Zone 1` |
| `0x02` | `u32` or `u64` | Zone id. Connections refer to it. The editor assigns new ids on every save. |
| `0x03` | `u32` | Number of cells |
| `0x04` | `u32` | Number of hints |
| `0x05` | `vec3` | Zone centre, world units |
| `0x06` | 4 × `f32` | Display colour, RGBA |
| `0x0D` | `u32` | *Likely* the zone's position in the list |
| `0x08`, `0x09` | `asciiz`, `f32` | One pair per hint: hint token, then hint value. Pairs follow `0x0D`. |

The file order is `0x02`, `0x04`, `0x03`, `0x01`, `0x05`, `0x06`, `0x0D`, then the hint pairs.
*Observed in shipped maps.*

Connection record minis:

| Mini | Type | Meaning |
|---|---|---|
| `0x01` | `u32` or `u64` | Id of the connected zone |
| `0x02` | `u32` | Connection type: a bit mask of the passability names in section 11 (Clear 1, Steep 2, Obstacle 4, RebelWall 8, EmpireWall 16, Water 32, Shield 64, InfantryOnly 128, Impassable 256). *Likely* the terrain an AI unit crosses between the zones. |

Cell record minis (a 9-byte body):

| Mini | Type | Meaning |
|---|---|---|
| `0x01` | 2 × `u16` | Vertex grid x, y |
| `0x02` | `u8` | Flag; 1 in every shipped cell. *Unknown.* |

The ids in `0x02` are rewritten on every save, and the editor may reorder cells and
connections. Compare zones by name and content, not by id or order.

## 15. Editor camera (0x01/0x10C and space 0x01/0x105)

The editor's view when the map was saved. Land maps store it as a mini list at `0x10C`; space
maps store the same stream as the raw body of `0x105`. It is 42 minis, ids `0x00`-`0x29`, 270
bytes, written in this order:

```
0x00-0x17, 0x28, 0x18-0x1B, 0x29, 0x1C-0x27
```

Minis `0x02`, `0x16` and `0x27` are 12 bytes, `0x17` and `0x1C` are 1 byte, the rest 4 bytes.

| Mini | Type | Meaning | Confidence |
|---|---|---|---|
| `0x00` | `f32` | Pitch, degrees. Default 50. | Confirmed with the original editor |
| `0x01` | `f32` | Yaw, degrees. Default 0. | Confirmed with the original editor |
| `0x02` | `vec3` | Camera target, world (x, y, 0) | Confirmed with the original editor |
| `0x03` | `f32` | Distance. Default 460 (land) or 1900 (space). | Confirmed with the original editor |
| `0x04` | `f32` | Copy of `0x03`. Write both. In shipped maps the two can differ in the last bits (by under 0.001 in all but 14 of 349 records). | Confirmed with the original editor |
| `0x12` | `f32` | *Likely* the pitch the editor's camera reset returns to: 50 in 328 of 349 shipped records | Likely |
| `0x14` | `f32` | *Likely* the distance the camera reset returns to: 460 on 154 of 172 land records, 1900 on 154 of 177 space records | Likely |
| `0x16` | `vec3` | Copy of the target, as the current editor saves it. Differs from `0x02` in 224 of 349 shipped records. | Confirmed with the original editor |
| `0x08`, `0x09`, `0x15` | `f32` | 55.0 in shipped maps (one record has 25.0 in `0x15`); *Likely* a field of view | Likely |
| `0x22`-`0x26` | `f32` | All 0 in 277 of 349 shipped records. Where set, `0x22` is mostly 50, `0x24` mostly 55 and `0x25` mostly 460 or 1900 (60000 in 6 records). | Unknown |
| `0x1F` | `u32` | Changes between saves | Unknown |
| `0x27` | 12 bytes | Uninitialized data; differs between editor sessions | Unknown |
| others | | | Unknown |

Every save rewrites this record. Whether the game reads any of it is *Unknown*; a writer can keep
it, or copy the default values above with the target at the map centre.

## 16. Fields stored in more than one place

The editor writes these together. A tool that changes one should change the others, or the file
becomes inconsistent with what the editor would save. *Confirmed with the original editor.*

| Change | Also write |
|---|---|
| Fog colour, enabled, start or end (environment `0x0F`, `0x10`, `0x11`, `0x12`) | The fog copy in `0x01/0x100/0x02` (section 9.3), if this is the current environment. |
| Weather (environment `0x13`) on a land map | Header `0x04` = `1 << weather`. |
| Wind heading (`0x2B`) or cloud speed (`0x2E`) | Terrain properties `0x10` = `(s·cos h, s·sin h, 0)`, with `h` the heading converted to radians and `s` the cloud speed. The editor computes each step in single precision. The wind speed `0x2C` does not take part. |
| Cloud size (`0x2D`) | Terrain properties `0x0F`, same value. |
| Cloud texture (`0x2F`) | Terrain properties `0x0E`, same text. |
| Object rotation (`0x4B0` `0x05`) | `0x4B0` `0x12`, same value. |
| Camera distance (`0x10C` `0x03`) | `0x10C` `0x04`, same value. |
| Grid size | Terrain properties `0x00`, `0x01`, `0x04`, the heightfield and passability lengths, header `0x10`/`0x11`, and the playable area. |
| Team-assignable object added, moved or deleted | Its team table entry (section 8). |
| `TEAM_nn_BASE_POSITION_MARKER` added, moved or deleted | Start positions (section 7) and header `0x12`. |
| Marker hint first set | `0x482`, `0x4B7`, and `0x4B0` mini `0x09`. |

## 17. Older (Empire at War era) files

Many shipped maps were saved by earlier versions of Petroglyph's tools. Differences a reader will
meet: *Observed in shipped maps.*

- **Shorter header.** Of the 381 shipped maps, 30 stop at header mini `0x07`, 2 at `0x08` and
  139 at `0x0A`, without the custom flag, world size or skirmish flag. Five more have the world
  size but neither `0x0B` nor `0x12`, and one has `0x0B` but stops at `0x0A`.
- **Shorter object records.** Older records lack the later `0x4B0` minis and use 4-byte address
  minis (section 12.2).
- **Cloud layers at `0x01/0x105` on land maps.** 16 shipped land maps carry a 267-byte `0x105`
  instead of the camera record `0x10C`. It sits before `0x10B`, not after it, and has the
  container flag set. Its body is seven chunks: one `0x106` (a mini list with one mini `0x00`,
  `u32`), five `0x107` (one cloud layer each, a 41-byte mini list in shipped maps) and one empty
  `0x108`. A `0x107` holds minis `0x01`-`0x04` (`f32` each) and `0x05` (`asciiz` texture name).
  The first layer matches the terrain properties' cloud fields. The Forces of Corruption editor
  drops the chunk on save and writes a default camera instead. The meaning of the minis is only
  partly known; see section 18.
- **Space maps without a camera.** 16 shipped space maps have no `0x105`.
- **Older environment, current-environment and playable-area records.** The same 32 maps (the
  16 land maps with cloud layers and the 16 space maps without a camera) have the shorter
  environment records of section 9.1, the six-byte or missing current-environment chunk of
  section 9.4 and the extra playable-area minis of section 13.
- **Records with `0x47A`.** 97 shipped object records, all in Empire at War maps, have a `0x47A`
  child with the container flag set. It holds two chunks: a `0x01` mini list (17 minis) and a
  `0x00` with the container flag set. The Forces of Corruption editor
  refuses to open any map that contains one, and opens the map once those children are removed.
  *Confirmed with the original editor.* Its contents are *Unknown*.
- **Data in `0x01/0x102/0x00`.** 30 shipped maps (demo, benchmark and some campaign maps) hold
  a small mini list there (ids `0x00` and `0x03`-`0x07`; one map has `0x01` and no `0x07`). The
  current editor cannot open those maps. *Unknown.*
- **Other chunks in the object list.** 33 shipped maps hold chunks other than `0x44C` in
  `0x01/0x102/0x01`: `0x460` (empty, or one `0x46B` mini list with mini `0x0A` and sometimes
  `0x1B`, 4 bytes each) and `0x0B` (empty, or a sequence of `0x0C` mini lists with minis
  `0x0D`, `0x0E`, `0x10` of 4 bytes, `0x0F` of 40 bytes, `0x11` of 1 byte and sometimes `0x1D`
  of 4 bytes). Their meaning is *Unknown*. Skip them when listing objects and keep them when
  writing.

## 18. Known unknowns

These bytes are known to exist; their meaning is not. Keep them unchanged.

| Where | What |
|---|---|
| Header `0x07` | A `u32`, 0 in new maps and in most shipped maps. |
| Environment `0x1B`, `0x1C` | Always 1.0. |
| Environment `0x21` | 0 in most shipped records, drifts between 0 and 1 in editor saves. |
| Environment `0x16`, `0x18` | Present in one older shipped record only. |
| Environment `0x24` | Labelled Weather Scenario Cutoff in the editor; it may also set the bloom cutoff. |
| `0x01/0x100/0x08` mini `0x2A` | `0xFFFFFFFF` in every shipped map that has it. |
| Scrolling banks `0x07`/`0x08` | Their effect in the game. |
| Surface type 17 | The editor lists an empty 18th entry. |
| Decal minis `0x00`, `0x01`, `0x0A`, `0x0B` | Constant values; `0x0A` and `0x0B` may be fade-out time and a permanent flag. |
| Track edge record middle value | No editor control. |
| Object minis `0x0C`, `0x0F`, `0x14`, `0x15`, `0x22`, `0x2A`, `0x2B`, `0x32`, `0x33`, `0x35`, `0x36`, `0x37`, `0x3B` | See section 12.2 for observed values. |
| Object child `0x46E` | Content of the marker record. |
| Ability slot minis `0x00`, `0x02` | One-byte parameters. |
| Build pad minis `0x00`, `0x01`, `0x03`-`0x06` | Only `0x02` is known. |
| Behaviour entry minis `0x01`, `0x02` | Always 0. |
| Hint zone child `0x0F`, cell flag, properties `0x0D` | `0x0F` is always empty and the cell flag always 1 in shipped maps. |
| Camera minis other than pitch, yaw, target and distance | Several are constant; some change on every save; `0x22`-`0x26` are all zero in most shipped records. Whether the game reads the camera at all. |
| Passability RebelWall, EmpireWall, Shield | Names exist; no map uses them; effect untested. |
| Obstacle (`0x004`) for flying units | Untested. |
| Older `0x105` cloud layer record | The `u32` in `0x106` is *Likely* a mask of enabled layers. In each `0x107`, *Likely*: `0x01` direction in degrees, `0x03` height, `0x04` speed, `0x05` texture; `0x02` is unknown. The empty `0x108`. |
| Object child `0x47A` | Older record; the meaning of its two chunks. |
| Playable area: land z components, older minis `0x00`-`0x04`, older space `0x06` | See section 13. |
| Object list chunks `0x460` and `0x0B` | Older maps only; see section 17. |
| `0x01/0x102/0x00` and `0x01/0x102/0x08` | Empty in current maps. |
| Preview image | A community preview extractor looks for a chunk of type `0x13` with image data. No such chunk was found in the shipped maps examined here. |

## 19. Reference implementation

TED-Edit's format kernel reads and writes `.ted` files losslessly and is the working code behind
this document. Where this document and the code disagree, trust the code and please report the
difference. Paths are relative to the repository root.

| Module | Covers |
|---|---|
| `kernel/eaw_formats/ted_format.py` | The container: chunk and mini framing, the path table of which bodies hold chunks or minis, and the writer that keeps unknown bytes. |
| `kernel/eaw_formats/ted_fields.py` | The field table: every named field with its path, mini id, type and value range. |
| `kernel/eaw_formats/ted_views.py` | Typed reads and writes of those fields. |
| `kernel/eaw_formats/ted_terrain.py` | Heightfield decoding and writes. |
| `kernel/eaw_formats/ted_passability.py` | The passability grid and its codes. |
| `kernel/eaw_formats/ted_objects.py` | The object list, object ids and the team table. |
| `kernel/eaw_formats/ted_object_synth.py` | Building a fresh object record as the editor writes one. |
| `kernel/eaw_formats/ted_build_pads.py` | Build pad starting objects. |
| `kernel/eaw_formats/ted_marker_hints.py` | Marker hints and saved behaviours. |
| `kernel/eaw_formats/ted_base_positions.py` | Rebuilding start positions (root `0x03`) and header `0x12`. |
| `kernel/eaw_formats/ted_tracks.py` | Rivers, roads and shorelines. |
| `kernel/eaw_formats/ted_decals.py` | Decals. |
| `kernel/eaw_formats/ted_hint_zones.py` | AI hint zones. |
| `kernel/eaw_formats/ted_envsets.py` | Adding, removing and selecting environments. |
| `kernel/eaw_formats/ted_materialsets.py` | Saving and loading the 64-slot texture layer list. |
| `kernel/eaw_formats/ted_blank.py` | Petroglyph's New Land and New Space templates, built from scratch. |
| `kernel/eaw_formats/ted_canvas.py` | Map sizes, resizing and the camera record layout. |
| `kernel/eaw_formats/ted_skirmish.py` | What a land or space map needs to work in skirmish. |
| `kernel/eaw_formats/crc.py` | The type-name CRC. |

The tests in `kernel/tests/` show each module on small hand-built maps.

## 20. Credits

- **Petroglyph** made the game, made it moddable, and released their map editor, which made
  most of this work possible.
- **Mike.NL** made the community's modding tools for these games.
- **ModCheck**, maintained by the Alamo Engine Tools contributors: its map parser was the
  starting reference for the chunk layout described here.
