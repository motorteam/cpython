/*
 * tape.c - deterministic record/replay of observable behavior
 *
 * See pycore_tape.h for the model, PYTHON.md for the design, RUBY.md for the
 * wire format (shared byte for byte with the Ruby port and with Watt).
 *
 *     byte 0   : format version (2)
 *     bytes 1..: zstd( postcard( SpooledTape ) )
 *
 * postcard is non-self-describing: fields emit in declaration order, integers
 * are LEB128 varints (zigzag for signed), Vec/String are varint-length-prefixed,
 * Option is 0x00 or 0x01 ++ payload.
 *
 * Nothing here may touch the interpreter. The chokepoints run before it exists
 * and after it is gone, so: PyMem_Raw* only, no PyObject, no exceptions.
 */

#include "Python.h"
#include "pycore_tape.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <zstd.h>

/* Matches Watt's CURRENT_SPOOL_FORMAT. */
#define TAPE_FORMAT_VERSION 2
#define TAPE_ZSTD_LEVEL 3

/* Bytes a tape may reach before it is dropped whole. A tape over this can't be
 * partially kept -- a truncated observation diverges on replay -- so we discard
 * it rather than write something misleading. Matches Watt's ceiling. */
#define TAPE_CEILING_BYTES (64 * 1024 * 1024)

/* The fqn of each effect, in enum order. */
static const char *const tape_effect_fqn[] = {
    "clock.realtime",
    "clock.monotonic",
    "random.bytes",
    "io.read",
    "io.write",
    "kernel.halt",
    "kernel.abort",
    "fs.open",
    "fs.close",
    "fs.stat",
    "fs.lstat",
    "fs.fstat",
    "fs.isatty",
    "fs.lseek",
    "fs.opendir",
    "fs.readdir",
    "fs.closedir",
    "env.snapshot",
    "net.getaddrinfo",
    "net.socket",
    "net.connect",
    "net.send",
    "net.recv",
    "net.select",
};

/* Effect signatures, for the Signature column of --tape-inspect. Python is
 * dynamically typed, but these effects are not: each has a fixed C shape, so we
 * can name it the way Watt names an external's type. `[[byte]]` is Watt's
 * spelling of an iov (a gather or scatter buffer). */
static const char *const tape_effect_sig[] = {
    "() -> (int, int)",             /* clock.realtime */
    "() -> (int, int)",             /* clock.monotonic */
    "(size, [[byte]]) -> int",      /* random.bytes  -- scatter: the filled buffer */
    "(int, [[byte]]) -> int",       /* io.read       -- scatter: the bytes read */
    "(int, [[byte]]) -> int",       /* io.write      -- gather: the bytes written */
    "() -> never",                  /* kernel.halt */
    "() -> never",                  /* kernel.abort */
    "([[byte]], int) -> int",       /* fs.open       -- gather: the path; -> fd */
    "(int) -> int",                 /* fs.close */
    "([[byte]], [[byte]]) -> int",  /* fs.stat       -- gather: path; scatter: struct stat */
    "([[byte]], [[byte]]) -> int",  /* fs.lstat */
    "(int, [[byte]]) -> int",       /* fs.fstat      -- scatter: struct stat */
    "(int) -> bool",                /* fs.isatty */
    "(int, int) -> int",            /* fs.lseek */
    "([[byte]]) -> int",            /* fs.opendir  -- gather: the path */
    "() -> [[byte]]",               /* fs.readdir  -- scatter: the entry name */
    "() -> int",                    /* fs.closedir */
    "() -> [[byte]]",               /* env.snapshot -- scatter: the whole environ */
    "([[byte]], [[byte]]) -> int",  /* net.getaddrinfo -- gather: host; scatter: the addrinfo list */
    "(int, int, int) -> int",       /* net.socket */
    "(int, [[byte]]) -> int",       /* net.connect -- gather: the sockaddr */
    "(int, [[byte]]) -> int",       /* net.send    -- gather: the bytes sent */
    "(int, [[byte]]) -> int",       /* net.recv    -- scatter: the bytes received */
    "() -> int",                    /* net.select  -- 0 ready, 1 timed out, -1 error */
};

/* ---- Growable byte buffer ------------------------------------------------ */

typedef struct {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} tape_buf;

static void
buf_reserve(tape_buf *b, size_t extra)
{
    if (b->len + extra <= b->cap) {
        return;
    }
    size_t cap = b->cap ? b->cap : 64;
    while (cap < b->len + extra) {
        cap *= 2;
    }
    b->ptr = PyMem_RawRealloc(b->ptr, cap);
    if (b->ptr == NULL) {
        Py_FatalError("tape: out of memory");
    }
    b->cap = cap;
}

static void
buf_push(tape_buf *b, const void *p, size_t n)
{
    if (n == 0) {
        return;
    }
    buf_reserve(b, n);
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
}

static void
buf_byte(tape_buf *b, uint8_t v)
{
    buf_reserve(b, 1);
    b->ptr[b->len++] = v;
}

static void
buf_free(tape_buf *b)
{
    PyMem_RawFree(b->ptr);
    b->ptr = NULL;
    b->len = b->cap = 0;
}

static void
sb_printf(tape_buf *b, const char *fmt, ...)
{
    va_list args;
    char chunk[512];
    va_start(args, fmt);
    int n = vsnprintf(chunk, sizeof(chunk), fmt, args);
    va_end(args);
    if (n > 0) {
        buf_push(b, chunk, (size_t)n < sizeof(chunk) ? (size_t)n : sizeof(chunk) - 1);
    }
}

/* A UTF-8 continuation byte -- never a character boundary. */
static int
utf8_cont_p(uint8_t b)
{
    return (b & 0xc0) == 0x80;
}

/* ---- postcard primitives ------------------------------------------------- */

/* LEB128 unsigned varint. */
static void
pc_uvarint(tape_buf *b, uint64_t v)
{
    do {
        uint8_t byte = v & 0x7f;
        v >>= 7;
        if (v) {
            byte |= 0x80;
        }
        buf_byte(b, byte);
    } while (v);
}

/* Zigzag, then LEB128 -- postcard's encoding for signed integers. */
static void
pc_svarint(tape_buf *b, int64_t v)
{
    pc_uvarint(b, ((uint64_t)v << 1) ^ (uint64_t)(v >> 63));
}

/* Vec<u8>: varint(len) ++ raw bytes. */
static void
pc_bytes(tape_buf *b, const void *p, size_t n)
{
    pc_uvarint(b, n);
    buf_push(b, p, n);
}

/* String: varint(len) ++ utf8. */
static void
pc_str(tape_buf *b, const char *s)
{
    pc_bytes(b, s, strlen(s));
}

/* ---- Recorder ------------------------------------------------------------ */

typedef struct {
    uint8_t arg_index;
    tape_buf bytes;
} tape_iov;

typedef struct {
    int32_t func_index;
    uint8_t action;
    tape_buf args;
    tape_buf ret;
    tape_iov *iovs;
    size_t n_iovs;
} tape_entry;

/* fds opened as code (importlib). Reads on these stay off the tape -- see the
 * comment on _PyTape_MarkCodeFd in pycore_tape.h. A flat bitmap: fds are small
 * and dense, and this must work with no allocator guarantees. */
#define TAPE_MAX_CODE_FD 4096

static struct {
    int recording;
    int replaying;
    char *path;

    /* record */
    tape_entry *entries;
    size_t n_entries;
    size_t cap_entries;
    size_t bytes;
    int dropped;

    /* replay */
    size_t cursor;

    uint8_t code_fd[TAPE_MAX_CODE_FD / 8];

    /* Nonzero while the import system is running: see _PyTape_PushImport. */
    int import_depth;
} tape;

int
_PyTape_Recording(void)
{
    return _PyTape_RecordingRaw() && tape.import_depth == 0;
}

int
_PyTape_Replaying(void)
{
    return _PyTape_ReplayingRaw() && tape.import_depth == 0;
}

/* See the comment in pycore_tape.h: the pause is about the module-finding
 * machinery, and some effects are never part of that. */
int
_PyTape_RecordingRaw(void)
{
    return tape.recording && !tape.dropped;
}

int
_PyTape_ReplayingRaw(void)
{
    return tape.replaying;
}

void
_PyTape_PushImport(void)
{
    tape.import_depth++;
}

void
_PyTape_PopImport(void)
{
    if (tape.import_depth > 0) {
        tape.import_depth--;
    }
}

void
_PyTape_MarkCodeFd(int fd)
{
    if (fd >= 0 && fd < TAPE_MAX_CODE_FD) {
        tape.code_fd[fd / 8] |= (uint8_t)(1u << (fd % 8));
    }
}

int
_PyTape_IsCodeFd(int fd)
{
    if (fd < 0 || fd >= TAPE_MAX_CODE_FD) {
        return 0;
    }
    return (tape.code_fd[fd / 8] >> (fd % 8)) & 1;
}

static void
clear_code_fd(int fd)
{
    if (fd >= 0 && fd < TAPE_MAX_CODE_FD) {
        tape.code_fd[fd / 8] &= (uint8_t)~(1u << (fd % 8));
    }
}

static void
tape_discard(void)
{
    tape.dropped = 1;
    tape.n_entries = 0;
    fprintf(stderr, "[tape] exceeded %d bytes; recording dropped\n", TAPE_CEILING_BYTES);
}

/* Start an entry, or NULL if the tape has been dropped.
 *
 * The *raw* predicate: whether an effect is paused during an import is the
 * chokepoint's decision, not the recorder's. Checking the paused predicate here
 * too would silently veto an entry a chokepoint had deliberately asked for --
 * which is exactly how the urandom read that seeds `import random` went missing.
 */
static tape_entry *
entry_begin(int func_index)
{
    if (!_PyTape_RecordingRaw()) {
        return NULL;
    }
    if (tape.n_entries == tape.cap_entries) {
        size_t cap = tape.cap_entries ? tape.cap_entries * 2 : 256;
        tape_entry *grown = PyMem_RawRealloc(tape.entries, cap * sizeof(tape_entry));
        if (grown == NULL) {
            tape_discard();
            return NULL;
        }
        tape.entries = grown;
        tape.cap_entries = cap;
    }
    tape_entry *e = &tape.entries[tape.n_entries];
    memset(e, 0, sizeof(*e));
    e->func_index = func_index;
    e->action = PY_TAPE_ACTION_RESUME;
    return e;
}

/* Capture one gather/scatter buffer against the ceiling. */
static void
entry_iov(tape_entry *e, uint8_t arg_index, const void *p, size_t n)
{
    if (e == NULL) {
        return;
    }
    if (tape.bytes + n > TAPE_CEILING_BYTES) {
        tape_discard();
        return;
    }
    tape_iov *grown = PyMem_RawRealloc(e->iovs, (e->n_iovs + 1) * sizeof(tape_iov));
    if (grown == NULL) {
        tape_discard();
        return;
    }
    e->iovs = grown;
    tape_iov *iov = &e->iovs[e->n_iovs++];
    iov->arg_index = arg_index;
    memset(&iov->bytes, 0, sizeof(iov->bytes));
    buf_push(&iov->bytes, p, n);
    tape.bytes += n;
}

static void
entry_commit(tape_entry *e)
{
    if (e == NULL) {
        return;
    }
    tape.bytes += e->args.len + e->ret.len;
    if (tape.bytes > TAPE_CEILING_BYTES) {
        tape_discard();
        return;
    }
    tape.n_entries++;
}

/* Little-endian scalar helpers. These mirror the raw memcpy Watt does out of
 * its kernel call buffer. */
static void
put_u32(tape_buf *b, uint32_t v)
{
    uint8_t le[4] = { v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff, (v >> 24) & 0xff };
    buf_push(b, le, 4);
}

static void
put_i64(tape_buf *b, int64_t v)
{
    uint8_t le[8];
    for (int i = 0; i < 8; i++) {
        le[i] = ((uint64_t)v >> (i * 8)) & 0xff;
    }
    buf_push(b, le, 8);
}

static uint32_t
get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int64_t
get_i64(const uint8_t *p)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= (uint64_t)p[i] << (i * 8);
    }
    return (int64_t)v;
}

/* ---- Replayer ------------------------------------------------------------ */

/*
 * Report a divergence and stop.
 *
 * Deliberately not a Python exception. In the Ruby port an effect could be
 * replayed during VM teardown, where exceptions are explicitly ignored -- so a
 * raise was swallowed and the run reported success. A divergence is not a
 * language-level error anyway: it means the replay is invalid and there is
 * nothing left to run. So say why, and leave.
 */
static void tape_diverged(const char *fmt, ...) Py_GCC_ATTRIBUTE((__noreturn__));

static void
tape_diverged(const char *fmt, ...)
{
    va_list args;
    fputs("[tape] divergence: ", stderr);
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
    fflush(stderr);
    _exit(EXIT_FAILURE);
}

/*
 * The next recorded entry. A func_index mismatch means the program diverged
 * from what was taped; there is nothing sound to do but stop. This assertion
 * *is* the divergence check, exactly as in Watt.
 */
static const tape_entry *
tape_next(int func_index)
{
    if (tape.cursor >= tape.n_entries) {
        tape_diverged("ran off the end of the tape at entry %zu; "
                      "expected no more effects, got %s",
                      tape.cursor, tape_effect_fqn[func_index]);
    }
    const tape_entry *e = &tape.entries[tape.cursor];
    if (e->func_index != func_index) {
        tape_diverged("entry %zu: recorded %s, but the program called %s",
                      tape.cursor, tape_effect_fqn[e->func_index],
                      tape_effect_fqn[func_index]);
    }
    tape.cursor++;
    return e;
}

static const tape_iov *
entry_find_iov(const tape_entry *e, uint8_t arg_index)
{
    for (size_t i = 0; i < e->n_iovs; i++) {
        if (e->iovs[i].arg_index == arg_index) {
            return &e->iovs[i];
        }
    }
    return NULL;
}

/* A window of `bytes` around `at`, for a divergence message. Showing the head
 * of the buffer is useless: the two agree up to `at` by definition, so the head
 * is always identical and tells the reader nothing. Show where they part. */
static void
excerpt(tape_buf *out, const uint8_t *bytes, size_t len, size_t at)
{
    const size_t before = 24, after = 36;
    size_t from = at > before ? at - before : 0;
    while (from > 0 && utf8_cont_p(bytes[from])) {
        from--;
    }
    size_t to = at + after < len ? at + after : len;
    while (to < len && utf8_cont_p(bytes[to])) {
        to++;
    }

    if (from > 0) {
        sb_printf(out, "\xe2\x80\xa6");  /* … */
    }
    for (size_t i = from; i < to; i++) {
        if (i == at) {
            sb_printf(out, "\xc2\xbb");  /* » marks the byte they disagree on */
        }
        switch (bytes[i]) {
          case '\n': sb_printf(out, "\\n"); break;
          case '\t': sb_printf(out, "\\t"); break;
          case '\r': sb_printf(out, "\\r"); break;
          default:
            if (bytes[i] >= 0x80 || (bytes[i] >= 0x20 && bytes[i] < 0x7f)) {
                buf_byte(out, bytes[i]);
            }
            else {
                sb_printf(out, "\\x%02x", bytes[i]);
            }
        }
    }
    if (to < len) {
        sb_printf(out, "\xe2\x80\xa6");
    }
    buf_byte(out, '\0');
}

/*
 * Replay never re-performs an effect -- the bytes go nowhere -- but a write is
 * the one effect where the program *hands us* its output, so we can check it.
 * Comparing the presented bytes against what was recorded turns replay into a
 * determinism assertion: it catches a program that reaches the same effects in
 * the same order but computes different output. Watt only checks func_index; we
 * get this nearly free, and it is the check that makes "record before a
 * refactor, replay after" actually mean something.
 */
static void
check_write_diverged(const tape_entry *e, const void *buf, size_t capa)
{
    const tape_iov *iov = entry_find_iov(e, 1);
    if (iov == NULL) {
        return;
    }
    size_t n = iov->bytes.len;
    if (n > capa) {
        n = capa;
    }
    if (memcmp(buf, iov->bytes.ptr, n) == 0) {
        return;
    }

    size_t at = 0;
    while (at < n && ((const uint8_t *)buf)[at] == iov->bytes.ptr[at]) {
        at++;
    }
    tape_buf was = {0}, now = {0};
    excerpt(&was, iov->bytes.ptr, iov->bytes.len, at);
    excerpt(&now, buf, capa, at);
    tape_diverged("entry %zu writes different bytes than were recorded.\n"
                  "  first difference at byte %zu\n"
                  "  recorded:  %s\n"
                  "  replayed:  %s",
                  tape.cursor - 1, at, (const char *)was.ptr, (const char *)now.ptr);
}

/* A path is a gather arg, so replay can check it too: a program that opens a
 * *different* file than the one recorded has diverged, and we would rather say
 * so than serve it the wrong bytes. */
static void
check_path_diverged(const tape_entry *e, const char *path)
{
    const tape_iov *iov = entry_find_iov(e, 0);
    if (iov == NULL) {
        return;
    }
    size_t len = strlen(path);
    if (len == iov->bytes.len && memcmp(path, iov->bytes.ptr, len) == 0) {
        return;
    }
    tape_diverged("entry %zu touches a different path than was recorded.\n"
                  "  recorded:  %.*s\n"
                  "  replayed:  %s",
                  tape.cursor - 1, (int)iov->bytes.len,
                  (const char *)iov->bytes.ptr, path);
}

/* ---- Effect: clocks ------------------------------------------------------ */

void
_PyTape_RecordClock(int effect, const struct timespec *ts)
{
    tape_entry *e = entry_begin(effect);
    if (e == NULL) {
        return;
    }
    put_i64(&e->ret, (int64_t)ts->tv_sec);
    put_i64(&e->ret, (int64_t)ts->tv_nsec);
    entry_commit(e);
}

void
_PyTape_ReplayClock(int effect, struct timespec *ts)
{
    const tape_entry *e = tape_next(effect);
    ts->tv_sec = (time_t)get_i64(e->ret.ptr);
    ts->tv_nsec = (long)get_i64(e->ret.ptr + 8);
}

/* ---- Effect: entropy ----------------------------------------------------- */

void
_PyTape_RecordRandom(const void *buf, size_t len, int ret)
{
    tape_entry *e = entry_begin(PY_TAPE_RANDOM_BYTES);
    if (e == NULL) {
        return;
    }
    put_u32(&e->args, (uint32_t)len);
    if (ret == 0) {
        entry_iov(e, 0, buf, len);   /* scatter: captured post-call */
    }
    put_i64(&e->ret, ret);
    entry_commit(e);
}

int
_PyTape_ReplayRandom(void *buf, size_t len)
{
    const tape_entry *e = tape_next(PY_TAPE_RANDOM_BYTES);
    const tape_iov *iov = entry_find_iov(e, 0);
    if (iov != NULL) {
        size_t n = iov->bytes.len < len ? iov->bytes.len : len;
        memcpy(buf, iov->bytes.ptr, n);
    }
    return (int)get_i64(e->ret.ptr);
}

/* ---- Effect: IO ---------------------------------------------------------- */

void
_PyTape_RecordRead(int fd, const void *buf, size_t capa, Py_ssize_t ret)
{
    tape_entry *e = entry_begin(PY_TAPE_IO_READ);
    if (e == NULL) {
        return;
    }
    put_u32(&e->args, (uint32_t)fd);
    put_u32(&e->args, (uint32_t)capa);
    if (ret > 0) {
        entry_iov(e, 1, buf, (size_t)ret);   /* scatter: only the filled prefix */
    }
    put_i64(&e->ret, (int64_t)ret);
    entry_commit(e);
}

Py_ssize_t
_PyTape_ReplayRead(int fd, void *buf, size_t capa)
{
    const tape_entry *e = tape_next(PY_TAPE_IO_READ);
    Py_ssize_t ret = (Py_ssize_t)get_i64(e->ret.ptr);
    const tape_iov *iov = entry_find_iov(e, 1);
    if (iov != NULL && ret > 0) {
        size_t n = iov->bytes.len < capa ? iov->bytes.len : capa;
        memcpy(buf, iov->bytes.ptr, n);
    }
    return ret;
}

/*
 * Capture the bytes the kernel *accepted* (`ret`), not the whole buffer we
 * presented. A short write retries with the remainder, so capturing the full
 * buffer each time would double-count the overlap; capturing the accepted prefix
 * means concatenating every io.write iov reconstructs the byte stream that
 * actually reached the fd, exactly.
 */
void
_PyTape_RecordWrite(int fd, const void *buf, size_t capa, Py_ssize_t ret)
{
    tape_entry *e = entry_begin(PY_TAPE_IO_WRITE);
    if (e == NULL) {
        return;
    }
    put_u32(&e->args, (uint32_t)fd);
    put_u32(&e->args, (uint32_t)capa);
    if (ret > 0) {
        entry_iov(e, 1, buf, (size_t)ret);
    }
    put_i64(&e->ret, (int64_t)ret);
    entry_commit(e);
}

Py_ssize_t
_PyTape_ReplayWrite(int fd, const void *buf, size_t capa)
{
    const tape_entry *e = tape_next(PY_TAPE_IO_WRITE);
    check_write_diverged(e, buf, capa);
    return (Py_ssize_t)get_i64(e->ret.ptr);
}

/* ---- Effect: filesystem -------------------------------------------------- */

/* Stash (ret, errno): both matter to the caller. Replaying errno is what lets a
 * recorded FileNotFoundError be raised again identically. */
static void
put_result(tape_entry *e, int64_t ret, int err)
{
    put_i64(&e->ret, ret);
    put_i64(&e->ret, (int64_t)err);
}

static int64_t
take_result(const tape_entry *e)
{
    errno = (int)get_i64(e->ret.ptr + 8);
    return get_i64(e->ret.ptr);
}

int
_PyTape_Open(const char *path, int flags, int mode)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_FS_OPEN);
        check_path_diverged(e, path);
        int fd = (int)take_result(e);
        if (fd < 0) {
            return fd;   /* the recorded open failed; errno is restored */
        }

        /*
         * Hand back a *real* descriptor, on /dev/null.
         *
         * The Ruby port could return the bare recorded fd number, because
         * rb_cloexec_open returns before its fcntl fixups. CPython's FileIO does
         * more with a fresh fd -- _Py_set_inheritable, _Py_set_blocking -- and
         * those fcntl calls fail with EBADF on a descriptor that was never
         * opened, so FileIO closes it and the whole open fails.
         *
         * A /dev/null fd makes those incidental calls succeed harmlessly, while
         * every *observable* property of the file still comes off the tape:
         * fstat, lseek, isatty and read are all served from it, so /dev/null's
         * real size, mode and content are never visible to the program. We never
         * touch the recorded path.
         */
        int real = open("/dev/null", O_RDWR);
        if (real < 0) {
            tape_diverged("replay could not open /dev/null: %s", strerror(errno));
        }
        return real;
    }

    int fd = open(path, flags, mode);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_OPEN);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)flags);
            entry_iov(e, 0, path, strlen(path));
            put_result(e, fd, err);
            entry_commit(e);
        }
    }
    errno = err;
    return fd;
}

int
_PyTape_Close(int fd)
{
    if (_PyTape_IsCodeFd(fd)) {
        clear_code_fd(fd);
        return close(fd);   /* a code fd is transparent to the tape */
    }
    clear_code_fd(fd);

    if (_PyTape_Replaying()) {
        /* Really close it: on replay this is the /dev/null descriptor handed
         * out by _PyTape_Open, and leaking one per open would exhaust the table.
         * The *result* still comes from the tape. */
        close(fd);
        return (int)take_result(tape_next(PY_TAPE_FS_CLOSE));
    }

    int ret = close(fd);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_CLOSE);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

int
_PyTape_Isatty(int fd)
{
    if (_PyTape_IsCodeFd(fd)) {
        return isatty(fd);
    }
    if (_PyTape_Replaying()) {
        return (int)take_result(tape_next(PY_TAPE_FS_ISATTY));
    }

    int ret = isatty(fd);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_ISATTY);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

off_t
_PyTape_Lseek(int fd, off_t offset, int whence)
{
    if (_PyTape_IsCodeFd(fd)) {
        return lseek(fd, offset, whence);
    }
    if (_PyTape_Replaying()) {
        return (off_t)take_result(tape_next(PY_TAPE_FS_LSEEK));
    }

    off_t ret = lseek(fd, offset, whence);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_LSEEK);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            put_u32(&e->args, (uint32_t)whence);
            put_result(e, (int64_t)ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

/* The three stat flavors differ only in how the file is named.
 *
 * `struct stat` is memcpy'd whole. It is platform-shaped, so a tape does not
 * travel between platforms -- already true of a tape's raw payloads. */
static int
tape_stat(int effect, const char *path, int fd, struct stat *st,
          int (*call)(const char *, int, struct stat *))
{
    if (fd >= 0 && _PyTape_IsCodeFd(fd)) {
        return call(path, fd, st);
    }
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(effect);
        if (path != NULL) {
            check_path_diverged(e, path);
        }
        const tape_iov *iov = entry_find_iov(e, 1);
        if (iov != NULL && iov->bytes.len == sizeof(*st)) {
            memcpy(st, iov->bytes.ptr, sizeof(*st));
        }
        return (int)take_result(e);
    }

    int ret = call(path, fd, st);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(effect);
        if (e != NULL) {
            if (path != NULL) {
                entry_iov(e, 0, path, strlen(path));
            }
            else {
                put_u32(&e->args, (uint32_t)fd);
            }
            if (ret == 0) {
                entry_iov(e, 1, st, sizeof(*st));   /* scatter: captured post-call */
            }
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

static int call_stat(const char *p, int fd, struct stat *st)  { (void)fd; return stat(p, st); }
static int call_lstat(const char *p, int fd, struct stat *st) { (void)fd; return lstat(p, st); }
static int call_fstat(const char *p, int fd, struct stat *st) { (void)p;  return fstat(fd, st); }

int _PyTape_Stat(const char *path, struct stat *st)
{
    return tape_stat(PY_TAPE_FS_STAT, path, -1, st, call_stat);
}

int _PyTape_Lstat(const char *path, struct stat *st)
{
    return tape_stat(PY_TAPE_FS_LSTAT, path, -1, st, call_lstat);
}

int _PyTape_Fstat(int fd, struct stat *st)
{
    return tape_stat(PY_TAPE_FS_FSTAT, NULL, fd, st, call_fstat);
}

/* ---- Effect: directory iteration ------------------------------------------ */

#include <dirent.h>

DIR *
_PyTape_Opendir(const char *path)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_FS_OPENDIR);
        check_path_diverged(e, path);
        int64_t ret = take_result(e);
        if (ret != 0) {
            return NULL;   /* the recorded opendir failed; errno is restored */
        }
        /* A real handle, so closedir() stays valid. Never actually read: every
         * entry is served from the tape below. */
        DIR *real = opendir("/");
        if (real == NULL) {
            tape_diverged("replay could not open \"/\": %s", strerror(errno));
        }
        return real;
    }

    DIR *dirp = opendir(path);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_OPENDIR);
        if (e != NULL) {
            entry_iov(e, 0, path, strlen(path));
            put_result(e, dirp == NULL ? -1 : 0, err);
            entry_commit(e);
        }
    }
    errno = err;
    return dirp;
}

struct dirent *
_PyTape_Readdir(DIR *dirp)
{
    /* readdir's contract is that it returns a pointer into storage it owns and
     * the caller copies d_name at once -- so a static is exactly right here. */
    static struct dirent slot;

    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_FS_READDIR);
        int64_t ret = take_result(e);
        if (ret != 0) {
            return NULL;   /* end of directory, or a recorded error */
        }
        const tape_iov *iov = entry_find_iov(e, 0);
        memset(&slot, 0, sizeof(slot));
        if (iov != NULL) {
            size_t n = iov->bytes.len;
            if (n >= sizeof(slot.d_name)) {
                n = sizeof(slot.d_name) - 1;
            }
            memcpy(slot.d_name, iov->bytes.ptr, n);
            slot.d_name[n] = '\0';
        }
        if (e->args.len >= 4) {
            slot.d_type = (unsigned char)get_u32(e->args.ptr);
        }
        return &slot;
    }

    errno = 0;
    struct dirent *ep = readdir(dirp);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_READDIR);
        if (e != NULL) {
            put_u32(&e->args, ep ? (uint32_t)ep->d_type : 0);
            if (ep != NULL) {
                entry_iov(e, 0, ep->d_name, strlen(ep->d_name));
            }
            put_result(e, ep == NULL ? -1 : 0, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ep;
}

int
_PyTape_Closedir(DIR *dirp)
{
    if (_PyTape_Replaying()) {
        /* Really close the "/" handle _PyTape_Opendir handed out, or we leak one
         * per listing. The result still comes from the tape. */
        closedir(dirp);
        return (int)take_result(tape_next(PY_TAPE_FS_CLOSEDIR));
    }

    int ret = closedir(dirp);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_FS_CLOSEDIR);
        if (e != NULL) {
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

/* ---- Effect: network ------------------------------------------------------- */

#include <netdb.h>
#include <sys/socket.h>

/*
 * An addrinfo list, flattened. Serialized as:
 *
 *   u32 count
 *   per node:  u32 flags, family, socktype, protocol, addrlen
 *              addrlen bytes of sockaddr
 *              u32 canonname_len, then that many bytes
 */
static void
pack_addrinfo(tape_buf *out, const struct addrinfo *res)
{
    uint32_t count = 0;
    for (const struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        count++;
    }
    put_u32(out, count);

    for (const struct addrinfo *ai = res; ai != NULL; ai = ai->ai_next) {
        put_u32(out, (uint32_t)ai->ai_flags);
        put_u32(out, (uint32_t)ai->ai_family);
        put_u32(out, (uint32_t)ai->ai_socktype);
        put_u32(out, (uint32_t)ai->ai_protocol);
        put_u32(out, (uint32_t)ai->ai_addrlen);
        buf_push(out, ai->ai_addr, ai->ai_addrlen);

        size_t cn = ai->ai_canonname ? strlen(ai->ai_canonname) : 0;
        put_u32(out, (uint32_t)cn);
        buf_push(out, ai->ai_canonname, cn);
    }
}

static struct addrinfo *
unpack_addrinfo(const uint8_t *p, size_t len)
{
    if (len < 4) {
        return NULL;
    }
    uint32_t count = get_u32(p);
    p += 4;

    struct addrinfo *head = NULL, **tail = &head;
    for (uint32_t i = 0; i < count; i++) {
        struct addrinfo *ai = PyMem_RawCalloc(1, sizeof(*ai));
        if (ai == NULL) {
            Py_FatalError("tape: out of memory");
        }
        ai->ai_flags    = (int)get_u32(p); p += 4;
        ai->ai_family   = (int)get_u32(p); p += 4;
        ai->ai_socktype = (int)get_u32(p); p += 4;
        ai->ai_protocol = (int)get_u32(p); p += 4;
        socklen_t alen  = (socklen_t)get_u32(p); p += 4;

        ai->ai_addrlen = alen;
        ai->ai_addr = PyMem_RawMalloc(alen ? alen : 1);
        if (ai->ai_addr == NULL) {
            Py_FatalError("tape: out of memory");
        }
        memcpy(ai->ai_addr, p, alen);
        p += alen;

        uint32_t cn = get_u32(p); p += 4;
        if (cn > 0) {
            ai->ai_canonname = PyMem_RawMalloc(cn + 1);
            if (ai->ai_canonname == NULL) {
                Py_FatalError("tape: out of memory");
            }
            memcpy(ai->ai_canonname, p, cn);
            ai->ai_canonname[cn] = '\0';
            p += cn;
        }
        *tail = ai;
        tail = &ai->ai_next;
    }
    return head;
}

int
_PyTape_Getaddrinfo(const char *node, const char *service,
                    const struct addrinfo *hints, struct addrinfo **res)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_NET_GETADDRINFO);
        if (node != NULL) {
            check_path_diverged(e, node);   /* resolving a different host is a divergence */
        }
        const tape_iov *iov = entry_find_iov(e, 1);
        *res = iov ? unpack_addrinfo(iov->bytes.ptr, iov->bytes.len) : NULL;
        return (int)take_result(e);
    }

    int ret = getaddrinfo(node, service, hints, res);

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_NET_GETADDRINFO);
        if (e != NULL) {
            if (node != NULL) {
                entry_iov(e, 0, node, strlen(node));
            }
            if (ret == 0 && *res != NULL) {
                tape_buf packed = {0};
                pack_addrinfo(&packed, *res);
                entry_iov(e, 1, packed.ptr, packed.len);
                buf_free(&packed);
            }
            put_result(e, ret, 0);   /* getaddrinfo returns its own error code */
            entry_commit(e);
        }
    }
    return ret;
}

void
_PyTape_Freeaddrinfo(struct addrinfo *res)
{
    if (!_PyTape_Replaying()) {
        freeaddrinfo(res);
        return;
    }
    /* These nodes came from unpack_addrinfo, not from libc. */
    while (res != NULL) {
        struct addrinfo *next = res->ai_next;
        PyMem_RawFree(res->ai_addr);
        PyMem_RawFree(res->ai_canonname);
        PyMem_RawFree(res);
        res = next;
    }
}

int
_PyTape_Socket(int domain, int type, int protocol)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_NET_SOCKET);
        int64_t ret = take_result(e);
        if (ret < 0) {
            return (int)ret;
        }
        /* A real, unconnected socket: creating one touches no network, and it
         * keeps setsockopt/fcntl/close working. connect/send/recv are served
         * from the tape, so it is never used. */
        int real = socket(domain, type, protocol);
        if (real < 0) {
            tape_diverged("replay could not create a socket: %s", strerror(errno));
        }
        return real;
    }

    int fd = socket(domain, type, protocol);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_NET_SOCKET);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)domain);
            put_u32(&e->args, (uint32_t)type);
            put_u32(&e->args, (uint32_t)protocol);
            put_result(e, fd, err);
            entry_commit(e);
        }
    }
    errno = err;
    return fd;
}

int
_PyTape_Connect(int fd, const struct sockaddr *addr, socklen_t len)
{
    if (_PyTape_Replaying()) {
        return (int)take_result(tape_next(PY_TAPE_NET_CONNECT));
    }

    int ret = connect(fd, addr, len);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_NET_CONNECT);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            entry_iov(e, 1, addr, len);
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

Py_ssize_t
_PyTape_Send(int fd, const void *buf, size_t len, int flags)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_NET_SEND);
        check_write_diverged(e, buf, len);   /* the bytes we send are our output */
        return (Py_ssize_t)take_result(e);
    }

    ssize_t ret = send(fd, buf, len, flags);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_NET_SEND);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            put_u32(&e->args, (uint32_t)len);
            if (ret > 0) {
                entry_iov(e, 1, buf, (size_t)ret);   /* the bytes actually accepted */
            }
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

Py_ssize_t
_PyTape_Recv(int fd, void *buf, size_t len, int flags)
{
    if (_PyTape_Replaying()) {
        const tape_entry *e = tape_next(PY_TAPE_NET_RECV);
        Py_ssize_t ret = (Py_ssize_t)take_result(e);
        const tape_iov *iov = entry_find_iov(e, 1);
        if (iov != NULL && ret > 0) {
            size_t n = iov->bytes.len < len ? iov->bytes.len : len;
            memcpy(buf, iov->bytes.ptr, n);
        }
        return ret;
    }

    ssize_t ret = recv(fd, buf, len, flags);
    int err = errno;

    if (_PyTape_Recording()) {
        tape_entry *e = entry_begin(PY_TAPE_NET_RECV);
        if (e != NULL) {
            put_u32(&e->args, (uint32_t)fd);
            put_u32(&e->args, (uint32_t)len);
            if (ret > 0) {
                entry_iov(e, 1, buf, (size_t)ret);   /* scatter: the filled prefix */
            }
            put_result(e, ret, err);
            entry_commit(e);
        }
    }
    errno = err;
    return ret;
}

int
_PyTape_RecordSelect(int verdict)
{
    tape_entry *e = entry_begin(PY_TAPE_NET_SELECT);
    if (e != NULL) {
        put_result(e, verdict, errno);
        entry_commit(e);
    }
    return verdict;
}

int
_PyTape_ReplaySelect(void)
{
    return (int)take_result(tape_next(PY_TAPE_NET_SELECT));
}

/* ---- Effect: the environment ---------------------------------------------- */

void
_PyTape_RecordEnv(const char *blob, size_t len)
{
    tape_entry *e = entry_begin(PY_TAPE_ENV_SNAPSHOT);
    if (e == NULL) {
        return;
    }
    entry_iov(e, 0, blob, len);
    put_result(e, 0, 0);
    entry_commit(e);
}

const char *
_PyTape_ReplayEnv(size_t *len)
{
    const tape_entry *e = tape_next(PY_TAPE_ENV_SNAPSHOT);
    const tape_iov *iov = entry_find_iov(e, 0);
    if (iov == NULL) {
        *len = 0;
        return NULL;
    }
    *len = iov->bytes.len;
    return (const char *)iov->bytes.ptr;
}

/* ---- Canonical addresses -------------------------------------------------- */

/* Open-addressed pointer -> stand-in map. Only objects whose address is actually
 * observed (id() or a default repr) ever land here, so it stays small. */
typedef struct {
    uintptr_t key;      /* 0 = empty */
    uintptr_t value;
} addr_slot;

static struct {
    addr_slot *slots;
    size_t cap;         /* always a power of two */
    size_t len;
    size_t next;        /* the next stand-in to hand out */
} addrs;

#define TAPE_ADDR_BASE 0x7f0000000000ULL   /* looks like a real heap address */
#define TAPE_ADDR_STEP 16                  /* CPython ids are 16-byte aligned */

static void
addrs_grow(void)
{
    size_t cap = addrs.cap ? addrs.cap * 2 : 1024;
    addr_slot *slots = PyMem_RawCalloc(cap, sizeof(addr_slot));
    if (slots == NULL) {
        Py_FatalError("tape: out of memory");
    }
    for (size_t i = 0; i < addrs.cap; i++) {
        if (addrs.slots[i].key == 0) {
            continue;
        }
        size_t j = (size_t)(addrs.slots[i].key >> 4) & (cap - 1);
        while (slots[j].key != 0) {
            j = (j + 1) & (cap - 1);
        }
        slots[j] = addrs.slots[i];
    }
    PyMem_RawFree(addrs.slots);
    addrs.slots = slots;
    addrs.cap = cap;
}

uintptr_t
_PyTape_CanonicalAddr(const void *ptr)
{
    uintptr_t key = (uintptr_t)ptr;
    if (key == 0) {
        return 0;
    }
    if (addrs.len * 2 >= addrs.cap) {
        addrs_grow();
    }

    size_t i = (size_t)(key >> 4) & (addrs.cap - 1);
    while (addrs.slots[i].key != 0) {
        if (addrs.slots[i].key == key) {
            return addrs.slots[i].value;
        }
        i = (i + 1) & (addrs.cap - 1);
    }

    /* First sighting. Note we never evict: if CPython reuses a freed address, the
     * new object gets the old stand-in -- which is exactly what CPython itself
     * does with real addresses, so the semantics match. */
    uintptr_t value = (uintptr_t)(TAPE_ADDR_BASE + addrs.next * TAPE_ADDR_STEP);
    addrs.next++;
    addrs.slots[i].key = key;
    addrs.slots[i].value = value;
    addrs.len++;
    return value;
}

/* ---- Encode -------------------------------------------------------------- */

static int64_t
now_millis(void)
{
    struct timespec ts;
    /* The recorder's own clock read must not land on the tape. */
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void
encode_spooled_tape(tape_buf *out, const char *entry_fqn)
{
    pc_str(out, "python");           /* assembly_hash -- see PYTHON.md */
    pc_str(out, entry_fqn);
    pc_svarint(out, now_millis());   /* recorded_at */
    buf_byte(out, 0);                /* session_id: None */
    pc_str(out, PY_VERSION);         /* build_id */

    pc_uvarint(out, tape.n_entries);
    for (size_t i = 0; i < tape.n_entries; i++) {
        const tape_entry *e = &tape.entries[i];
        pc_svarint(out, e->func_index);
        buf_byte(out, e->action);
        pc_bytes(out, e->args.ptr, e->args.len);
        pc_uvarint(out, e->n_iovs);
        for (size_t j = 0; j < e->n_iovs; j++) {
            buf_byte(out, e->iovs[j].arg_index);
            pc_bytes(out, e->iovs[j].bytes.ptr, e->iovs[j].bytes.len);
        }
        pc_bytes(out, e->ret.ptr, e->ret.len);
    }
}

/* Write the tape: a version byte, then a zstd frame. Written to a temp path and
 * renamed, so a reader never sees a partial file. */
static void
tape_write_file(void)
{
    tape_buf body = {0};
    encode_spooled_tape(&body, "__main__");

    size_t bound = ZSTD_compressBound(body.len);
    uint8_t *z = PyMem_RawMalloc(bound);
    if (z == NULL) {
        buf_free(&body);
        return;
    }
    size_t zlen = ZSTD_compress(z, bound, body.ptr, body.len, TAPE_ZSTD_LEVEL);
    if (ZSTD_isError(zlen)) {
        fprintf(stderr, "[tape] zstd failed: %s\n", ZSTD_getErrorName(zlen));
        goto done;
    }

    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s.tmp", tape.path);

    FILE *f = fopen(tmp, "wb");
    if (f == NULL) {
        fprintf(stderr, "[tape] cannot open %s: %s\n", tmp, strerror(errno));
        goto done;
    }
    uint8_t version = TAPE_FORMAT_VERSION;
    int ok = fwrite(&version, 1, 1, f) == 1 && fwrite(z, 1, zlen, f) == zlen;
    ok = (fclose(f) == 0) && ok;

    if (!ok || rename(tmp, tape.path) != 0) {
        fprintf(stderr, "[tape] cannot write %s: %s\n", tape.path, strerror(errno));
        unlink(tmp);
        goto done;
    }
    fprintf(stderr, "[tape] %zu entries -> %s (%zu bytes)\n",
            tape.n_entries, tape.path, zlen + 1);

  done:
    PyMem_RawFree(z);
    buf_free(&body);
}

/* ---- Decode -------------------------------------------------------------- */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} tape_reader;

static uint64_t
rd_uvarint(tape_reader *r)
{
    uint64_t v = 0;
    int shift = 0;
    while (r->p < r->end) {
        uint8_t byte = *r->p++;
        v |= (uint64_t)(byte & 0x7f) << shift;
        if (!(byte & 0x80)) {
            return v;
        }
        shift += 7;
    }
    tape_diverged("truncated varint");
}

static int64_t
rd_svarint(tape_reader *r)
{
    uint64_t v = rd_uvarint(r);
    return (int64_t)(v >> 1) ^ -(int64_t)(v & 1);
}

static uint8_t
rd_byte(tape_reader *r)
{
    if (r->p >= r->end) {
        tape_diverged("truncated tape");
    }
    return *r->p++;
}

static void
rd_bytes(tape_reader *r, tape_buf *out)
{
    size_t n = (size_t)rd_uvarint(r);
    if ((size_t)(r->end - r->p) < n) {
        tape_diverged("truncated payload");
    }
    memset(out, 0, sizeof(*out));
    buf_push(out, r->p, n);
    r->p += n;
}

static void
rd_skip_str(tape_reader *r)
{
    size_t n = (size_t)rd_uvarint(r);
    if ((size_t)(r->end - r->p) < n) {
        tape_diverged("truncated string");
    }
    r->p += n;
}

static void
tape_read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        fprintf(stderr, "[tape] cannot open %s: %s\n", path, strerror(errno));
        exit(EXIT_FAILURE);
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 1) {
        fprintf(stderr, "[tape] %s is empty\n", path);
        exit(EXIT_FAILURE);
    }

    uint8_t *raw = PyMem_RawMalloc((size_t)size);
    if (raw == NULL || fread(raw, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "[tape] short read on %s\n", path);
        exit(EXIT_FAILURE);
    }
    fclose(f);

    if (raw[0] != TAPE_FORMAT_VERSION) {
        fprintf(stderr, "[tape] unsupported format version %d (expected %d)\n",
                raw[0], TAPE_FORMAT_VERSION);
        exit(EXIT_FAILURE);
    }

    unsigned long long dlen = ZSTD_getFrameContentSize(raw + 1, (size_t)size - 1);
    if (dlen == ZSTD_CONTENTSIZE_ERROR || dlen == ZSTD_CONTENTSIZE_UNKNOWN) {
        fprintf(stderr, "[tape] %s is not a valid zstd frame\n", path);
        exit(EXIT_FAILURE);
    }
    uint8_t *body = PyMem_RawMalloc((size_t)dlen);
    size_t got = ZSTD_decompress(body, (size_t)dlen, raw + 1, (size_t)size - 1);
    if (ZSTD_isError(got)) {
        fprintf(stderr, "[tape] zstd decode failed: %s\n", ZSTD_getErrorName(got));
        exit(EXIT_FAILURE);
    }
    PyMem_RawFree(raw);

    tape_reader r = { body, body + got };
    rd_skip_str(&r);                    /* assembly_hash */
    rd_skip_str(&r);                    /* entry_fqn */
    (void)rd_svarint(&r);               /* recorded_at */
    if (rd_byte(&r)) { rd_skip_str(&r); }  /* session_id: Option<String> */
    rd_skip_str(&r);                    /* build_id */

    tape.n_entries = (size_t)rd_uvarint(&r);
    tape.entries = PyMem_RawCalloc(tape.n_entries ? tape.n_entries : 1,
                                   sizeof(tape_entry));
    for (size_t i = 0; i < tape.n_entries; i++) {
        tape_entry *e = &tape.entries[i];
        e->func_index = (int32_t)rd_svarint(&r);
        e->action = rd_byte(&r);
        rd_bytes(&r, &e->args);
        e->n_iovs = (size_t)rd_uvarint(&r);
        e->iovs = e->n_iovs ? PyMem_RawCalloc(e->n_iovs, sizeof(tape_iov)) : NULL;
        for (size_t j = 0; j < e->n_iovs; j++) {
            e->iovs[j].arg_index = rd_byte(&r);
            rd_bytes(&r, &e->iovs[j].bytes);
        }
        rd_bytes(&r, &e->ret);
    }
    PyMem_RawFree(body);
}

/* ---- Inspect ------------------------------------------------------------- */

#define TAPE_INSPECT_MAX_CELL 48
#define TAPE_INSPECT_COLS 5

/* Display width: UTF-8 characters, not bytes. Padding by byte count would
 * misalign every row containing a multi-byte character, and Python's strings are
 * UTF-8 -- box-drawing output is not an edge case. */
static size_t
cell_width(const tape_buf *b)
{
    size_t w = 0;
    for (size_t i = 0; i < b->len; i++) {
        if (!utf8_cont_p(b->ptr[i])) {
            w++;
        }
    }
    return w;
}

/*
 * Render a payload the way Watt renders a value: text as a quoted, escaped
 * string; binary as hex. Watt picks by static type; we have none, so we pick by
 * content. High bytes count as text -- Python strings are UTF-8, so a payload
 * full of box-drawing characters is text, not binary.
 */
static void
render_payload(tape_buf *out, const uint8_t *p, size_t len)
{
    size_t textish = 0;
    for (size_t i = 0; i < len; i++) {
        if (p[i] == '\n' || p[i] == '\t' || p[i] == '\r'
            || (p[i] >= 0x20 && p[i] < 0x7f) || p[i] >= 0x80) {
            textish++;
        }
    }
    int as_text = len > 0 && textish * 10 >= len * 9;   /* >=90% */
    size_t show = len < TAPE_INSPECT_MAX_CELL ? len : TAPE_INSPECT_MAX_CELL;

    if (as_text) {
        while (show > 0 && show < len && utf8_cont_p(p[show])) {
            show--;   /* never cut a multi-byte character in half */
        }
        buf_byte(out, '"');
        for (size_t i = 0; i < show; i++) {
            switch (p[i]) {
              case '\n': sb_printf(out, "\\n"); break;
              case '\t': sb_printf(out, "\\t"); break;
              case '\r': sb_printf(out, "\\r"); break;
              case '"':  sb_printf(out, "\\\""); break;
              case '\\': sb_printf(out, "\\\\"); break;
              default:
                if (p[i] >= 0x80 || (p[i] >= 0x20 && p[i] < 0x7f)) {
                    buf_byte(out, p[i]);
                }
                else {
                    sb_printf(out, "\\x%02x", p[i]);
                }
            }
        }
        buf_byte(out, '"');
    }
    else {
        buf_byte(out, '<');
        for (size_t i = 0; i < show; i++) {
            sb_printf(out, i ? " %02x" : "%02x", p[i]);
        }
        buf_byte(out, '>');
    }
    if (show < len) {
        sb_printf(out, " (+%zu bytes)", len - show);
    }
}

/* Effects whose first gather arg is a filesystem path. */
static int
path_effect_p(int func_index)
{
    return func_index == PY_TAPE_FS_OPEN
        || func_index == PY_TAPE_FS_STAT
        || func_index == PY_TAPE_FS_LSTAT
        || func_index == PY_TAPE_FS_OPENDIR
        || func_index == PY_TAPE_NET_GETADDRINFO;
}

static void
render_args(tape_buf *out, const tape_entry *e)
{
    const uint8_t *a = e->args.ptr;
    switch (e->func_index) {
      case PY_TAPE_IO_READ:
      case PY_TAPE_IO_WRITE:
        if (e->args.len >= 8) {
            sb_printf(out, "fd %u, %u", (unsigned)get_u32(a), (unsigned)get_u32(a + 4));
        }
        break;
      case PY_TAPE_RANDOM_BYTES:
      case PY_TAPE_FS_CLOSE:
      case PY_TAPE_FS_FSTAT:
      case PY_TAPE_FS_ISATTY:
      case PY_TAPE_FS_LSEEK:
      case PY_TAPE_NET_CONNECT:
      case PY_TAPE_NET_SEND:
      case PY_TAPE_NET_RECV:
        if (e->args.len >= 4) {
            sb_printf(out, "%u", (unsigned)get_u32(a));
        }
        break;
      case PY_TAPE_FS_READDIR: {
        const tape_iov *nm = entry_find_iov(e, 0);
        if (nm != NULL) {
            render_payload(out, nm->bytes.ptr, nm->bytes.len);
        }
        break;
      }
      default:
        if (path_effect_p(e->func_index)) {
            /* The path is a gather arg, not a scalar; show it here rather than
             * burying it among the iovs in the Action column. */
            const tape_iov *p = entry_find_iov(e, 0);
            if (p != NULL) {
                render_payload(out, p->bytes.ptr, p->bytes.len);
            }
        }
        break;
    }
}

static void
render_action(tape_buf *out, const tape_entry *e)
{
    if (e->action == PY_TAPE_ACTION_HALT || e->action == PY_TAPE_ACTION_ABORT) {
        long long status = e->ret.len >= 8 ? (long long)get_i64(e->ret.ptr) : 0;
        sb_printf(out, "%s(%lld)",
                  e->action == PY_TAPE_ACTION_HALT ? "halt" : "abort", status);
        return;
    }

    sb_printf(out, "resume(");
    if (e->func_index == PY_TAPE_CLOCK_REALTIME || e->func_index == PY_TAPE_CLOCK_MONOTONIC) {
        if (e->ret.len >= 16) {
            sb_printf(out, "%lld.%09lld", (long long)get_i64(e->ret.ptr),
                      (long long)get_i64(e->ret.ptr + 8));
        }
    }
    else if (e->ret.len >= 8) {
        sb_printf(out, "%lld", (long long)get_i64(e->ret.ptr));
    }
    for (size_t i = 0; i < e->n_iovs; i++) {
        if (e->iovs[i].arg_index == 0 && path_effect_p(e->func_index)) {
            continue;   /* already the Args column; don't repeat it */
        }
        sb_printf(out, ", iov[%u]=", (unsigned)e->iovs[i].arg_index);
        render_payload(out, e->iovs[i].bytes.ptr, e->iovs[i].bytes.len);
    }
    buf_byte(out, ')');
}

static void
rule(size_t width, char fill)
{
    putchar('+');
    for (size_t i = 0; i < width; i++) {
        putchar(fill);
    }
    puts("+");
}

/* Print the tape as a table, in the shape of `watt tape inspect`: outer borders
 * only, a +===+ rule under the header, three spaces between columns. */
void
_PyTape_Inspect(const char *path)
{
    tape_read_file(path);

    static const char *const header[TAPE_INSPECT_COLS] = {
        "#", "Func", "Signature", "Args", "Action"
    };

    size_t nrows = tape.n_entries + 1;
    tape_buf *cells = PyMem_RawCalloc(nrows * TAPE_INSPECT_COLS, sizeof(tape_buf));

    for (int c = 0; c < TAPE_INSPECT_COLS; c++) {
        sb_printf(&cells[c], "%s", header[c]);
    }
    for (size_t i = 0; i < tape.n_entries; i++) {
        const tape_entry *e = &tape.entries[i];
        tape_buf *row = &cells[(i + 1) * TAPE_INSPECT_COLS];
        sb_printf(&row[0], "%zu", i);
        sb_printf(&row[1], "%s", tape_effect_fqn[e->func_index]);
        sb_printf(&row[2], "%s", tape_effect_sig[e->func_index]);
        render_args(&row[3], e);
        render_action(&row[4], e);
    }

    size_t w[TAPE_INSPECT_COLS] = {0};
    for (size_t r = 0; r < nrows; r++) {
        for (int c = 0; c < TAPE_INSPECT_COLS; c++) {
            size_t len = cell_width(&cells[r * TAPE_INSPECT_COLS + c]);
            if (len > w[c]) {
                w[c] = len;
            }
        }
    }

    size_t inner = 2;
    for (int c = 0; c < TAPE_INSPECT_COLS; c++) {
        inner += w[c] + (c ? 3 : 0);
    }

    rule(inner, '-');
    for (size_t r = 0; r < nrows; r++) {
        fputs("| ", stdout);
        for (int c = 0; c < TAPE_INSPECT_COLS; c++) {
            if (c) {
                fputs("   ", stdout);
            }
            tape_buf *cell = &cells[r * TAPE_INSPECT_COLS + c];
            fwrite(cell->ptr, 1, cell->len, stdout);
            for (size_t pad = cell_width(cell); pad < w[c]; pad++) {
                putchar(' ');
            }
        }
        puts(" |");
        if (r == 0) {
            rule(inner, '=');
        }
    }
    rule(inner, '-');

    for (size_t i = 0; i < nrows * TAPE_INSPECT_COLS; i++) {
        buf_free(&cells[i]);
    }
    PyMem_RawFree(cells);
}

/* ---- Lifecycle ----------------------------------------------------------- */

static char *
tape_strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *out = PyMem_RawMalloc(n);
    if (out == NULL) {
        Py_FatalError("tape: out of memory");
    }
    memcpy(out, s, n);
    return out;
}

void
_PyTape_RecordTo(const char *path)
{
    tape.recording = 1;
    tape.path = tape_strdup(path);
}

void
_PyTape_ReplayFrom(const char *path)
{
    tape.replaying = 1;
    tape.path = tape_strdup(path);
    tape_read_file(path);
}

void
_PyTape_Finish(int exit_status)
{
    int aborted = exit_status != EXIT_SUCCESS;

    if (tape.replaying) {
        /* The terminal entry is consumed here, not by a chokepoint -- so a run
         * that reached every recorded effect ends with the cursor one short. */
        int expected = aborted ? PY_TAPE_KERNEL_ABORT : PY_TAPE_KERNEL_HALT;
        const tape_entry *e = tape_next(expected);

        int64_t recorded = e->ret.len >= 8 ? get_i64(e->ret.ptr) : 0;
        if (recorded != (int64_t)exit_status) {
            tape_diverged("recorded exit status %lld, but the program exited %d",
                          (long long)recorded, exit_status);
        }
        if (tape.cursor != tape.n_entries) {
            fprintf(stderr, "[tape] replay stopped %zu entries early; program diverged\n",
                    tape.n_entries - tape.cursor);
        }
        else {
            fprintf(stderr, "[tape] replayed %zu entries, no divergence\n", tape.n_entries);
        }

        /* Stop replaying. Py_FinalizeEx still reads the monotonic clock on its
         * way out, and those reads happen *after* the program ended -- they are
         * not part of what was recorded, and serving them off the end of the
         * tape would report a divergence that did not happen. Recording stops
         * here for the same reason. */
        tape.replaying = 0;
        return;
    }

    if (!tape.recording) {
        return;
    }
    if (tape.dropped) {
        fprintf(stderr, "[tape] recording was dropped; nothing written\n");
        return;
    }

    /* Terminal entry carrying the exit status, so a reader can tell a clean exit
     * from a crash -- Watt's Halt/Abort. */
    tape_entry *e = entry_begin(aborted ? PY_TAPE_KERNEL_ABORT : PY_TAPE_KERNEL_HALT);
    if (e != NULL) {
        e->action = aborted ? PY_TAPE_ACTION_ABORT : PY_TAPE_ACTION_HALT;
        put_i64(&e->ret, (int64_t)exit_status);
        entry_commit(e);
    }

    tape.recording = 0;   /* stop taping our own writes, and finalization's */
    tape_write_file();
}
