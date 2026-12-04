# AI use in Topopatch

AI coding tools, including OpenAI Codex and Claude Code, wrote most of Topopatch’s code under active human direction. As maintainer, I decide what the tool should do, try it on meshes in Blender, and judge whether the results are worth keeping. I’m responsible for what I choose to release.

Topopatch has been extensively optimized for the time you spend waiting for a mesh operation to finish. Much of the geometry work runs in Rust, and the engine can evaluate candidate fills in parallel. I’ve given code size relatively little weight when a larger implementation makes a practical difference in Blender.

I’ve tested Topopatch both in real modeling work and through an extensive automated test suite. A fill can pass a geometry check and still produce edge flow I wouldn’t want to model with. Problems found in Blender help shape the regression tests, including small synthetic meshes that reproduce troublesome cases.

Topopatch is still under development. If you prefer to avoid software written primarily by AI, you should give Topopatch a pass.
