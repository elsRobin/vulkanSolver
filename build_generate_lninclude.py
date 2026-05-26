import os
import sys

src_dir = r'C:/Users/hp/Desktop/OpenFOAM-v2512/src'
out_dir = r'C:/Users/hp/Desktop/OpenFOAM-v2512/src/vulkanSolver/build/foam_lnInclude'

trees = ['OpenFOAM', 'finiteVolume', 'meshTools', 'OSspecific']

os.makedirs(out_dir, exist_ok=True)

# Filenames that conflict with standard C / C++ library headers.
# If we include these in lnInclude, GCC will find OpenFOAM's version
# instead of the system one (since -I paths are searched before system paths),
# causing compilation errors (e.g., mbstate_t missing, recursive includes).
# OpenFOAM's wmake handles this by using a different include mechanism;
# we must exclude these explicitly.
STD_CONFLICT_NAMES = {
    # Time.H (resolves to time.h on Windows case-insensitive FS)
    # conflicts with C Standard Library <ctime> which internally includes <time.h>
    'Time.H', 'Time.h', 'time.h',
    # string.H resolves to string.h on Windows, conflicts with <cstring>
    'string.H',
}

linked = {}
dups = 0
skipped_conflict = 0
total = 0

for tree in trees:
    tree_root = os.path.join(src_dir, tree)
    if not os.path.isdir(tree_root):
        continue
    for dirpath, dirnames, filenames in os.walk(tree_root):
        for fname in filenames:
            if fname.endswith('.H'):
                # Check for standard library name conflicts
                base = fname  # e.g., time.h" or "label.H
                if base in STD_CONFLICT_NAMES:
                    skipped_conflict += 1
                    continue
                src = os.path.join(dirpath, fname)
                dst_name = fname  # Keep .H extension as-is
                dst = os.path.join(out_dir, dst_name)
                if fname in linked:
                    dups += 1
                    # Skip duplicate filename (keep first found, like wmake)
                    continue
                try:
                    # Try hard link first (fast, no space cost)
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.link(src, dst)
                    linked[fname] = src
                    total += 1
                except OSError:
                    # Fallback: copy if cross-device or permission issue
                    import shutil
                    shutil.copy2(src, dst)
                    linked[fname] = src
                    total += 1

print(f'lnInclude: {total} headers linked ({dups} duplicates skipped, {skipped_conflict} std-conflict exclusions)')
print(f'Output: {out_dir}')
sys.stdout.flush()
