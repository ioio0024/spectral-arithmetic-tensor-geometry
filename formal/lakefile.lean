import Lake
open Lake DSL

package «satg» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «SATG» where
  roots := #[`SATG]
