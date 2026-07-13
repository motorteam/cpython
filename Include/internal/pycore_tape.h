#ifndef Py_INTERNAL_TAPE_H
#define Py_INTERNAL_TAPE_H
/*
 * Deterministic record/replay of a Python program's observable behavior.
 *
 * A "tape" is a log of every crossing of the program->host boundary, and
 * nothing else. Replay re-runs the program but serves each effect from the
 * tape instead of calling libc, so execution is reproduced exactly.
 *
 * Effects are captured at CPython's raw-syscall layer, not at the Python-object
 * layer. See PYTHON.md for the design and RUBY.md for the model and wire format
 * (which this shares byte for byte).
 *
 * Everything here must be callable with no interpreter: the chokepoints run
 * during startup and during finalization. So: PyMem_Raw* only, no PyObject, no
 * exceptions.
 */
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

#include <stdint.h>
#include <sys/stat.h>
#include <time.h>

/*
 * The effect table -- Python's equivalent of Watt's kernel externals. The index
 * is the `func_index` written to the tape, so this is **append only**:
 * reordering it invalidates every existing tape.
 *
 * 0-12 deliberately match the Ruby port's table, so a tape from either language
 * has the same shape and the same reader can walk it.
 */
enum _PyTapeEffect {
    PY_TAPE_CLOCK_REALTIME  = 0,
    PY_TAPE_CLOCK_MONOTONIC = 1,
    PY_TAPE_RANDOM_BYTES    = 2,
    PY_TAPE_IO_READ         = 3,
    PY_TAPE_IO_WRITE        = 4,
    PY_TAPE_KERNEL_HALT     = 5,
    PY_TAPE_KERNEL_ABORT    = 6,
    PY_TAPE_FS_OPEN         = 7,
    PY_TAPE_FS_CLOSE        = 8,
    PY_TAPE_FS_STAT         = 9,
    PY_TAPE_FS_LSTAT        = 10,
    PY_TAPE_FS_FSTAT        = 11,
    PY_TAPE_FS_ISATTY       = 12,
    PY_TAPE_FS_LSEEK        = 13,
    /* Directory iteration. readdir returns entries in raw filesystem order --
     * no sort -- so it is nondeterministic across machines and across any change
     * to the directory. And without it on the tape, a program that lists a
     * directory cannot be replayed once the directory is gone. */
    PY_TAPE_FS_OPENDIR      = 14,
    PY_TAPE_FS_READDIR      = 15,
    PY_TAPE_FS_CLOSEDIR     = 16,
    /* The environment, snapshotted once when the tape is armed. */
    PY_TAPE_ENV_SNAPSHOT    = 17,
    /* Network. DNS is the big one: getaddrinfo depends on the resolver, the
     * network, and the day. */
    PY_TAPE_NET_GETADDRINFO = 18,
    PY_TAPE_NET_SOCKET      = 19,
    PY_TAPE_NET_CONNECT     = 20,
    PY_TAPE_NET_SEND        = 21,
    PY_TAPE_NET_RECV        = 22,
    /* The readiness verdict from poll/select. We do not model fd readiness --
     * only what the poll decided: ready, timed out, or failed. */
    PY_TAPE_NET_SELECT      = 23,
    PY_TAPE_EFFECT_MAX
};

/* Outcome tag for a recorded entry. Mirrors Watt's `Action`. */
enum _PyTapeAction {
    PY_TAPE_ACTION_HALT   = 0,
    PY_TAPE_ACTION_ABORT  = 1,
    PY_TAPE_ACTION_RESUME = 2
};

PyAPI_FUNC(int) _PyTape_Recording(void);
PyAPI_FUNC(int) _PyTape_Replaying(void);

/*
 * As above, but ignoring the import pause.
 *
 * The pause exists to keep the module-finding machinery off the tape -- the stat
 * of every sys.path entry, the open of a .pyc. But some effects are never
 * "loading the program", and pausing them does not omit noise, it omits state
 * the program goes on to depend on:
 *
 *   - Entropy. `import random` auto-seeds the module-level Random() from
 *     urandom, and that single read determines the program's entire random
 *     stream. Pause it and a program that never calls random.seed() cannot be
 *     replayed at all.
 *
 *   - The clock. A module can read the time at import and hold on to it.
 *
 *   - Reads and writes on a *data* fd. A module's top-level code printing a
 *     warning, or reading a config file, is the program behaving -- not the
 *     interpreter loading it. (Reads of *code* are still excluded, by the code-fd
 *     tag, which is the right mechanism for that.)
 */
PyAPI_FUNC(int) _PyTape_RecordingRaw(void);
PyAPI_FUNC(int) _PyTape_ReplayingRaw(void);

/* True if a tape is active at all. Chokepoints test this first, so an untaped
 * run pays one predictable branch and nothing else. */
#define _PyTape_ACTIVE() (_PyTape_Recording() || _PyTape_Replaying())

extern void _PyTape_RecordTo(const char *path);
extern void _PyTape_ReplayFrom(const char *path);

/* Decode a tape and print it as a table -- `watt tape inspect`. */
extern void _PyTape_Inspect(const char *path);

/* Seal the tape. Called from Py_RunMain once the program has finished. */
extern void _PyTape_Finish(int exit_status);

/* ---- Per-effect record/replay pairs -------------------------------------- */

extern void _PyTape_RecordClock(int effect, const struct timespec *ts);
extern void _PyTape_ReplayClock(int effect, struct timespec *ts);

extern void _PyTape_RecordRandom(const void *buf, size_t len, int ret);
extern int  _PyTape_ReplayRandom(void *buf, size_t len);

extern void    _PyTape_RecordRead(int fd, const void *buf, size_t capa, Py_ssize_t ret);
extern Py_ssize_t _PyTape_ReplayRead(int fd, void *buf, size_t capa);

extern void    _PyTape_RecordWrite(int fd, const void *buf, size_t capa, Py_ssize_t ret);
extern Py_ssize_t _PyTape_ReplayWrite(int fd, const void *buf, size_t capa);

/* ---- Filesystem: drop-in wrappers ----------------------------------------
 * Each has the syscall's exact signature and semantics, errno included. Under a
 * tape they serve from it or record to it; otherwise they *are* the syscall.
 *
 * On replay these never touch the filesystem: open hands back the recorded fd
 * without opening anything, and every later call on that fd is served from the
 * tape. An fd operation we failed to record would therefore hit a descriptor
 * that was never opened, and fail loudly -- which is what we want.
 */
extern int _PyTape_Open(const char *path, int flags, int mode);
extern int _PyTape_Close(int fd);
extern int _PyTape_Isatty(int fd);
extern int _PyTape_Fstat(int fd, struct stat *st);
extern int _PyTape_Stat(const char *path, struct stat *st);
extern int _PyTape_Lstat(const char *path, struct stat *st);
extern off_t _PyTape_Lseek(int fd, off_t offset, int whence);

/*
 * Directory iteration.
 *
 * On replay _PyTape_Opendir hands back a real DIR* (on "/") so that closedir and
 * friends stay valid, exactly as _PyTape_Open hands back a real fd on /dev/null.
 * The real handle is never actually read: every entry comes off the tape.
 *
 * _PyTape_Readdir returns a pointer to a static dirent, which is readdir's own
 * contract -- callers copy d_name immediately.
 */
#include <dirent.h>
extern DIR *_PyTape_Opendir(const char *path);
extern struct dirent *_PyTape_Readdir(DIR *dirp);
extern int _PyTape_Closedir(DIR *dirp);

/*
 * The environment, captured once when the tape is armed rather than at each
 * read: os.environ is a dict snapshotted during interpreter startup, long before
 * the tape exists, so there is no per-read chokepoint to hook. Replay overwrites
 * the dict with what the recording saw.
 */
extern void _PyTape_RecordEnv(const char *blob, size_t len);
extern const char *_PyTape_ReplayEnv(size_t *len);

/* ---- Network: drop-in wrappers -------------------------------------------
 *
 * On replay _PyTape_Socket creates a *real* socket -- unconnected, so it does no
 * network IO -- and hands that back. Creating a socket is inert; it is connect,
 * send and recv that touch the world, and those are served from the tape. A real
 * descriptor means setsockopt, fcntl and close all keep working, exactly as the
 * /dev/null fd does for files.
 *
 * getaddrinfo's result is a malloc'd linked list, so replay rebuilds it and
 * _PyTape_Freeaddrinfo frees *our* nodes rather than handing them to libc.
 */
#include <netdb.h>
#include <sys/socket.h>

PyAPI_FUNC(int)  _PyTape_Getaddrinfo(const char *node, const char *service,
                                const struct addrinfo *hints, struct addrinfo **res);
PyAPI_FUNC(void) _PyTape_Freeaddrinfo(struct addrinfo *res);
PyAPI_FUNC(int)  _PyTape_Socket(int domain, int type, int protocol);
PyAPI_FUNC(int)  _PyTape_Connect(int fd, const struct sockaddr *addr, socklen_t len);
PyAPI_FUNC(Py_ssize_t) _PyTape_Send(int fd, const void *buf, size_t len, int flags);
PyAPI_FUNC(Py_ssize_t) _PyTape_Recv(int fd, void *buf, size_t len, int flags);

/*
 * The verdict of a poll()/select() on a socket: 0 ready, 1 timed out, -1 error.
 *
 * sock.settimeout() puts a socket in non-blocking mode, so connect() returns
 * EINPROGRESS and CPython waits here -- and settimeout is what every HTTP client
 * does. There is no need to model *why* the fd became ready, only what the wait
 * decided, so the verdict alone goes on the tape.
 */
PyAPI_FUNC(int) _PyTape_RecordSelect(int verdict);
PyAPI_FUNC(int) _PyTape_ReplaySelect(void);

/*
 * Imports are a runtime effect in Python, unlike Ruby (whose stdlib is compiled
 * into the binary). A trivial script reads ~700KB of .py/.pyc at import; taping
 * that would drown the program's actual behavior in stdlib bytecode.
 *
 * So code is not an effect. PEP 578's io.open_code marks "open this file as
 * code", and importlib uses it for both source and bytecode -- we tag those fds
 * and keep their reads off the tape. The replay guarantee becomes "same
 * interpreter, same stdlib, same program", which is exactly what it already was
 * for Ruby and for Watt.
 */
extern void _PyTape_MarkCodeFd(int fd);
extern int  _PyTape_IsCodeFd(int fd);

/*
 * Pause the tape across the import system.
 *
 * Tagging code fds keeps module *contents* off the tape, but finding a module is
 * itself a storm of filesystem probing -- a stat of every sys.path entry, a
 * listdir for the finder cache, then open/fstat/lseek/close of the .pyc. None of
 * that is the program's behavior; it is how the program gets loaded. And it is
 * not stable run to run, so taping it makes every tape diverge.
 *
 * So the tape is paused for the duration of an import. Under recording nothing
 * is written; under replay the real syscalls run, which is what we want -- the
 * modules are on disk, and replay is supposed to load the same ones.
 *
 * The cost: IO performed by a module's top-level code, at import time, is not
 * taped. That is the same trade Ruby makes by compiling its stdlib into the
 * binary, and Watt by identifying the program with a hash instead of recording
 * it. See PYTHON.md.
 */
extern void _PyTape_PushImport(void);
extern void _PyTape_PopImport(void);

/*
 * A deterministic stand-in for an object's address.
 *
 * CPython's id() is the raw pointer (PyLong_FromVoidPtr, bltinmodule.c) and the
 * default repr prints it ("<Foo object at %p>", typeobject.c). Both move with
 * ASLR and allocation history, so under a tape they are pure nondeterminism --
 * and unlike Ruby (whose object_id is a monotonic counter) this leaks into
 * ordinary output: print(obj) on a class without __str__ is completely routine.
 *
 * So under a tape, hand out a sequential stand-in instead: the first address
 * asked about gets one, the second another, and the same address always gets the
 * same one. Allocation order is deterministic (CPython is refcounted), so the
 * order these are *requested* in is deterministic too, and replay reproduces
 * them exactly.
 *
 * Values are spaced like real addresses (16-byte aligned, high base) so a repr
 * still reads like a repr.
 */
extern uintptr_t _PyTape_CanonicalAddr(const void *ptr);

#ifdef __cplusplus
}
#endif
#endif /* !Py_INTERNAL_TAPE_H */
