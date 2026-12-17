//! By convention, root.zig is the root source file when making a package.
const std = @import("std");
const Io = std.Io;

/// Consumers of the module can only access declarations in this root file,
/// so the database API living in `db.zig` is re-exported here.
pub const db = @import("db.zig");

/// Typed dot-product kernels used by the search fast path.
pub const kernels = @import("kernels.zig");

/// The advisory IVF index.
pub const ivf = @import("ivf.zig");

/// The wire protocol: request interpreter and response formatting.
pub const proto = @import("proto.zig");

/// Optional snapshot + WAL persistence.
pub const store = @import("store.zig");

// Importing the file from a `test` block makes `zig build test` analyze it,
// so the database unit tests actually run. Without this, the lazy analyzer
// skips `db.zig` entirely (the re-export above is not a reference).
test {
    _ = @import("db.zig");
    _ = @import("ivf.zig");
    _ = @import("kernels.zig");
    _ = @import("proto.zig");
    _ = @import("store.zig");
}
