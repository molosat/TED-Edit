# Architecture map

- **Session and controllers** (`tededit/session.py`, `tededit/controllers/`) own document histories, tools, settings and commands. Both shells bind to their shared schema.
- **Shell lifecycle** (`tededit/ui/shells/`, `tededit/ui/interface_switch.py`) owns mount, parking, rollback and per-interface layouts. The view host retains native viewport ownership through swaps.
- **Placement choice** (`tededit/controllers/objects.py`) validates against the unfiltered provider on catalogue changes, independently of Legacy search, so neither shell needs to build a picker before Place or Scatter is available.
- **Classic pane** (`tededit/ui/classic/pages.py`, `pane.py`) declares nine ordered pages and lazily binds their rows. Tool changes choose a home page; page actions select the last tool owned by that page. Objects setting/availability notifications refresh conditional row labels. Parked or switching pages stay dirty until shown after `finished`; links release on failed construction. No document state belongs to a page.
- **Classic field rows** (`tededit/ui/classic/field_row.py`) reuse `FieldEditor` codecs and frozen pending-edit targets for environment and texture material fields. Their source-specific session/controller handlers defer decoding while parked or switching; environment status notices explain refusals, which invalidate the display signature and reload stored values.
- **Classic lazy docks** (`tededit/ui/classic/lazy_dock.py`, `tededit/ui/shells/legacy.py`) retain lightweight named layout envelopes. First show creates the existing dock body and its bindings, with separate initializer links that roll back on failure; failed construction restores session record selection, playback and active document target; passive main-window refreshes visit only built bodies. Visible restored bodies and stale or newly selected pages wait until a timed swap finishes. Settings relies on its editor constructor for its single initial configuration.
- **Classic chrome** (`tededit/ui/classic/style.py`, `menus.py`, `status.py`) owns scoped styling, menu placement and the eleven status panes. Modern and the application style remain independent.

Classic tool flow: shared session tool notification -> pane routing -> lazy page -> schema binder. A page action reverses that flow through the session controller.

Classic layout flow: named envelopes -> Qt state version 2 inside the existing layout envelope -> per-shell save/restore. Reset layout re-docks and hides auxiliary panels without touching documents.
