//! The files the viewer offers a mode: every file of one kind under the data root by
//! name, the one it started with when that lies elsewhere, for an input a mode does
//! without, none, and for one it can make itself, an entry that names no file. The
//! panel picks `selected`; the viewer hands it to the renderer and records it as
//! `active` once the renderer accepts it.

const std = @import("std");
const Io = std.Io;
const DataRoot = @import("../assets/DataRoot.zig");
const Renderer = @import("../render/Renderer.zig");

const InputList = @This();

/// Paths owned.
files: []Renderer.InputFile,
/// The labels, each NUL-terminated, as `ImGui_Combo` takes them: `none_label` first
/// with `optional`, then the generated entry's, then a directory entry's file stem or
/// a startup file's path as given. Empty without entries.
labels: [:0]u8,
/// Whether entry 0 is none, before the files.
optional: bool,
/// Whether an entry that names no file comes next, before the files.
generated: bool,
active: usize,
selected: usize,

pub const none_label = "none";

/// Lists <data>/`directory_path`/*`file_extension` by name, after none with
/// `optional` and an entry labelled `generated` that names no file, and makes
/// `startup` active: listed among them when it is one of them, else first; none when
/// `optional` and null. A missing or unreadable directory lists nothing from it.
pub fn init(
    gpa: std.mem.Allocator,
    io: Io,
    data_root: DataRoot,
    directory_path: []const u8,
    file_extension: []const u8,
    startup: ?Renderer.InputFile,
    optional: bool,
    generated: ?[]const u8,
) error{OutOfMemory}!InputList {
    var files: std.ArrayList(Renderer.InputFile) = .empty;
    var labels: std.ArrayList(u8) = .empty;
    defer labels.deinit(gpa);
    errdefer {
        for (files.items) |file| gpa.free(file.path);
        files.deinit(gpa);
    }
    var active: ?usize = null;
    const stems = try data_root.listStems(gpa, io, directory_path, file_extension);
    defer DataRoot.freeStems(gpa, stems);
    for (stems) |listed| {
        const path = try std.mem.concat(gpa, u8, &.{ directory_path, std.fs.path.sep_str, listed, file_extension });
        errdefer gpa.free(path);
        if (startup) |file| {
            if (file.dir.handle == data_root.dir.handle and std.mem.eql(u8, file.path, path)) active = files.items.len;
        }
        try files.append(gpa, .{ .io = io, .dir = data_root.dir, .path = path });
        try labels.appendSlice(gpa, listed);
        try labels.append(gpa, 0);
    }
    if (startup) |file| if (active == null) {
        const path = try gpa.dupe(u8, file.path);
        errdefer gpa.free(path);
        try files.insert(gpa, 0, .{ .io = io, .dir = file.dir, .path = path });
        try labels.insert(gpa, 0, 0);
        try labels.insertSlice(gpa, 0, file.path);
        active = 0;
    };
    for ([_]?[]const u8{ generated, if (optional) none_label else null }) |first| {
        const first_label = first orelse continue;
        try labels.insert(gpa, 0, 0);
        try labels.insertSlice(gpa, 0, first_label);
        if (active) |*index| index.* += 1;
    }
    const owned_labels = try labels.toOwnedSliceSentinel(gpa, 0);
    errdefer gpa.free(owned_labels);
    return .{ .files = try files.toOwnedSlice(gpa), .labels = owned_labels, .optional = optional, .generated = generated != null, .active = active orelse 0, .selected = active orelse 0 };
}

pub fn len(list: *const InputList) usize {
    return list.firstFile() + list.files.len;
}

/// The entries before the files.
fn firstFile(list: *const InputList) usize {
    return @as(usize, @intFromBool(list.optional)) + @intFromBool(list.generated);
}

/// Whether entry `index` is the one that names no file.
pub fn isGenerated(list: *const InputList, index: usize) bool {
    return list.generated and index == @intFromBool(list.optional);
}

/// Entry `index`'s file, or null for none and for the generated entry.
pub fn entry(list: *const InputList, index: usize) ?Renderer.InputFile {
    if (index < list.firstFile()) return null;
    return list.files[index - list.firstFile()];
}

pub fn deinit(list: *InputList, gpa: std.mem.Allocator) void {
    for (list.files) |file| gpa.free(file.path);
    gpa.free(list.files);
    gpa.free(list.labels);
    list.* = undefined;
}

/// The config's name for entry `index`: its label, or empty for none.
pub fn stem(list: *const InputList, index: usize) []const u8 {
    return if (list.optional and index == 0) "" else list.label(index);
}

/// The label of entry `index`.
pub fn label(list: *const InputList, index: usize) []const u8 {
    var labels = std.mem.splitScalar(u8, list.labels, 0);
    for (0..index) |_| _ = labels.next();
    return labels.next().?;
}

/// Selects the entry labelled `wanted`, or none for an empty name; returns whether
/// there is one.
pub fn select(list: *InputList, wanted: []const u8) bool {
    if (list.optional and wanted.len == 0) {
        list.selected = 0;
        return true;
    }
    for (0..list.len()) |index| {
        if (std.mem.eql(u8, list.label(index), wanted)) {
            list.selected = index;
            return true;
        }
    }
    return false;
}

const testing = std.testing;

test "the directory's files list by name, and the startup file joins them or comes first" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(testing.io, "cache/neural");
    for ([_][]const u8{ "b.emlp", "a.emlp", "notes.txt", "default.emlp" }) |name| {
        const path = try std.fs.path.join(testing.allocator, &.{ "cache/neural", name });
        defer testing.allocator.free(path);
        try tmp.dir.writeFile(testing.io, .{ .sub_path = path, .data = "" });
    }
    const root: DataRoot = .{ .dir = tmp.dir, .path = "data" };
    const listed: Renderer.InputFile = .{ .io = testing.io, .dir = tmp.dir, .path = "cache/neural/default.emlp" };
    var list: InputList = try .init(testing.allocator, testing.io, root, "cache/neural", ".emlp", listed, false, null);
    defer list.deinit(testing.allocator);
    try testing.expectEqual(3, list.files.len);
    try testing.expectEqual(2, list.active);
    try testing.expectEqualStrings("a", list.label(0));
    try testing.expectEqualStrings("default", list.label(2));
    try testing.expectEqualStrings("cache/neural/b.emlp", list.files[1].path);
    try testing.expect(list.select("b"));
    try testing.expectEqual(1, list.selected);
    try testing.expect(!list.select("c"));
    try testing.expectEqual(1, list.selected);

    const elsewhere: Renderer.InputFile = .{ .io = testing.io, .dir = tmp.dir, .path = "trained/x.emlp" };
    var first: InputList = try .init(testing.allocator, testing.io, root, "cache/neural", ".emlp", elsewhere, false, null);
    defer first.deinit(testing.allocator);
    try testing.expectEqual(4, first.files.len);
    try testing.expectEqual(0, first.active);
    try testing.expectEqualStrings("trained/x.emlp", first.label(0));
    try testing.expectEqualStrings("a", first.label(1));

    var empty: InputList = try .init(testing.allocator, testing.io, root, "cache/clouds", ".ecld", null, false, null);
    defer empty.deinit(testing.allocator);
    try testing.expectEqual(0, empty.files.len);
}

test "an optional list puts none first, and selects it for an empty name" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(testing.io, "cache/neural");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "cache/neural/a.emlp", .data = "" });
    const root: DataRoot = .{ .dir = tmp.dir, .path = "data" };
    var list: InputList = try .init(testing.allocator, testing.io, root, "cache/neural", ".emlp", null, true, null);
    defer list.deinit(testing.allocator);
    try testing.expectEqual(2, list.len());
    try testing.expectEqual(0, list.active);
    try testing.expectEqual(null, list.entry(0));
    try testing.expectEqualStrings(none_label, list.label(0));
    try testing.expectEqualStrings("cache/neural/a.emlp", list.entry(1).?.path);
    try testing.expect(list.select("a"));
    try testing.expectEqual(1, list.selected);
    try testing.expect(list.select(""));
    try testing.expectEqual(0, list.selected);

    const listed: Renderer.InputFile = .{ .io = testing.io, .dir = tmp.dir, .path = "cache/neural/a.emlp" };
    var started: InputList = try .init(testing.allocator, testing.io, root, "cache/neural", ".emlp", listed, true, null);
    defer started.deinit(testing.allocator);
    try testing.expectEqual(1, started.active);
}

test "a generated entry lists after none and before the files, and names no file" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(testing.io, "cache/clouds");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "cache/clouds/a.ecld", .data = "" });
    const root: DataRoot = .{ .dir = tmp.dir, .path = "data" };
    const listed: Renderer.InputFile = .{ .io = testing.io, .dir = tmp.dir, .path = "cache/clouds/a.ecld" };
    var list: InputList = try .init(testing.allocator, testing.io, root, "cache/clouds", ".ecld", listed, true, "procedural");
    defer list.deinit(testing.allocator);
    try testing.expectEqual(3, list.len());
    try testing.expectEqual(2, list.active);
    try testing.expect(list.isGenerated(1) and !list.isGenerated(0) and !list.isGenerated(2));
    try testing.expectEqual(null, list.entry(1));
    try testing.expectEqualStrings("procedural", list.stem(1));
    try testing.expect(list.select("procedural"));
    try testing.expectEqual(1, list.selected);
}
