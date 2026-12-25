// sigill_where.so: report WHERE a SIGILL (or SIGSEGV/SIGBUS/SIGFPE) happened, on boxes without gdb.
// 2026-11-13 Claude, for the forge AVX-only `import vllm._C` crash.
//   gcc -O1 -fPIC -shared -o sigill_where.so sigill_where.c -ldl
//   LD_PRELOAD=$PWD/sigill_where.so python -c 'import vllm._C'
// Prints: signal, faulting address, the object it lies in (dladdr: file, load base, offset) and the nearest exported
// symbol, plus the first 16 instruction bytes, so `objdump -d --start-address=<offset>` on that file names the op.
// Then re-raises with the default action, so exit status / core behaviour are unchanged.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

static int pinned;

static void report(int sig, siginfo_t *si, void *uctx) {
    (void)uctx;
    void *pc = si->si_addr;  // for SIGILL/SIGFPE this is the faulting instruction; for SIGSEGV the bad data address
    char buf[1024];
    int n = snprintf(buf, sizeof buf, "\n[sigill_where] signal %d (%s) at %p\n", sig, strsignal(sig), pc);
    Dl_info di;
    int in_obj = 0;
    if (si->si_code <= 0) {  // sent by kill()/raise(): si_addr holds sender data, not a code address
        n += snprintf(buf + n, sizeof buf - n, "[sigill_where] sent by a process (si_code %d, pid %d), no fault address\n",
                      si->si_code, (int)si->si_pid);
    } else if (dladdr(pc, &di) && di.dli_fname) {
        in_obj = 1;
        unsigned long off = (unsigned long)((char *)pc - (char *)di.dli_fbase);
        n += snprintf(buf + n, sizeof buf - n, "[sigill_where] in %s (base %p) offset 0x%lx\n", di.dli_fname,
                      di.dli_fbase, off);
        if (di.dli_sname)
            n += snprintf(buf + n, sizeof buf - n, "[sigill_where] nearest symbol %s + 0x%lx\n", di.dli_sname,
                          (unsigned long)((char *)pc - (char *)di.dli_saddr));
        n += snprintf(buf + n, sizeof buf - n,
                      "[sigill_where] objdump -d --start-address=0x%lx --stop-address=0x%lx %s\n", off, off + 32,
                      di.dli_fname);
    } else {
        n += snprintf(buf + n, sizeof buf - n, "[sigill_where] address not in any loaded object\n");
    }
    if ((sig == SIGILL || sig == SIGFPE) && in_obj) {  // only read bytes we know are mapped code
        n += snprintf(buf + n, sizeof buf - n, "[sigill_where] bytes:");
        const unsigned char *p = (const unsigned char *)pc;
        for (int i = 0; i < 16 && n < (int)sizeof buf - 4; i++) n += snprintf(buf + n, sizeof buf - n, " %02x", p[i]);
        n += snprintf(buf + n, sizeof buf - n, "\n");
    }
    if (write(2, buf, n) < 0) { /* nothing else to do */ }
    pinned = 0;
    signal(sig, SIG_DFL);
    raise(sig);
}

// SIGILL_WHERE_PIN=1: refuse later attempts (torch, faulthandler, ...) to replace the SIGILL handler, so the report
// still prints when a library installs its own handler after us. Other signals are passed through untouched.
int sigaction(int signum, const struct sigaction *act, struct sigaction *oldact) {
    static int (*real)(int, const struct sigaction *, struct sigaction *);
    if (!real) real = dlsym(RTLD_NEXT, "sigaction");
    if (pinned && signum == SIGILL && act) {
        if (oldact) real(signum, NULL, oldact);
        return 0;  // pretend success, keep ours
    }
    return real(signum, act, oldact);
}

// glibc signal() does not go through the sigaction symbol, so pin it too.
sighandler_t signal(int signum, sighandler_t handler) {
    static sighandler_t (*real)(int, sighandler_t);
    if (!real) real = dlsym(RTLD_NEXT, "signal");
    if (pinned && signum == SIGILL) return SIG_DFL;  // pretend success, keep ours
    return real(signum, handler);
}

__attribute__((constructor)) static void install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = report;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    const char *pin = getenv("SIGILL_WHERE_PIN");
    pinned = pin && pin[0] == '1';
}
