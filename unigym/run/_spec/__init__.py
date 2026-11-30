"""Authoring and construction-freeze inputs for a run.

This package turns programmatic builder arguments into the run config schema
(:mod:`.assembly`) and freezes construction knobs into a ``RunConfig`` plus the
runner-owned sync config (:mod:`.inputs`).  It never imports the private build
package; the build depends on this package, not the other way around.
"""
