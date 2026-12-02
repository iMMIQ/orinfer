//! Versioned, weight-independent model execution packages and installer facade.
pub use orinfer_engine_core::operators::{
    BufferContract, ExecutionPackage, default_cache, dynamic, generated,
};

pub mod install {
    use crate::artifact::Result;
    pub use orinfer_engine_core::operators::install::InstalledPackage;
    use std::path::Path;

    pub fn install(archive: &Path, cache: &Path) -> Result<InstalledPackage> {
        #[cfg(feature = "ascend")]
        {
            orinfer_engine_core::operators::install::install_with(
                archive,
                cache,
                Some(&orinfer_ascend::validate_installed_package),
            )
        }
        #[cfg(not(feature = "ascend"))]
        {
            orinfer_engine_core::operators::install::install_with(archive, cache, None)
        }
    }

    #[cfg(test)]
    mod tests;
}
