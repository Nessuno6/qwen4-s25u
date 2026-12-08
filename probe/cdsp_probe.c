#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>

#define CDSP_DOMAIN_ID 3

// FastRPC remote_session_control request IDs
#define FASTRPC_THREAD_PARAMS        1
#define DSPRPC_CONTROL_LATENCY       2
#define DSPRPC_GET_DSP_INFO          3
#define DSPRPC_CONTROL_WAKELOCK      4
#define DSPRPC_GET_DOMAIN            5
#define FASTRPC_RELATIVE_THREAD_PRIORITY 6
#define FASTRPC_REMOTE_PROCESS_KILL  7
#define FASTRPC_SESSION_CLOSE        8
#define DSPRPC_CONTROL_UNSIGNED_MODULE 8 // wait - let's check both or query handle_control!

// Actually in remote.h:
// remote_handle_control:
//   DSPRPC_CONTROL_LATENCY = 1
//   DSPRPC_CONTROL_WAKELOCK = 3
//   DSPRPC_GET_DSP_INFO = 4
// remote_session_control:
//   FASTRPC_THREAD_PARAMS = 1
//   DSPRPC_CONTROL_UNSIGNED_MODULE = 8  (struct remote_rpc_control_unsigned_module { int domain; int enable; })
//   FASTRPC_GET_DSP_INFO = 3  (Wait: let's probe remote_handle_control & remote_session_control cleanly)

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

struct remote_dsp_capability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
};

// remote_handle_control req=2 is DSPRPC_GET_DSP_INFO
#define HC_DSPRPC_GET_DSP_INFO 2

typedef int (*pfn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*pfn_remote_handle_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*pfn_remote_handle64_open)(const char *name, uint64_t *ph);
typedef int (*pfn_remote_handle64_close)(uint64_t h);
typedef void (*pfn_rpcmem_init)(void);
typedef void *(*pfn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*pfn_rpcmem_free)(void *po);
typedef int (*pfn_rpcmem_to_fd)(void *po);

int main(void) {
    printf("=== S25 Ultra CDSP FastRPC Probe ===\n");

    int fd = open("/dev/fastrpc-cdsp", O_RDWR);
    printf("open(/dev/fastrpc-cdsp, O_RDWR): fd=%d errno=%d (%s)\n", fd, errno, strerror(errno));
    if (fd >= 0) close(fd);

    fd = open("/dev/fastrpc-cdsp", O_RDONLY);
    printf("open(/dev/fastrpc-cdsp, O_RDONLY): fd=%d errno=%d (%s)\n", fd, errno, strerror(errno));
    if (fd >= 0) close(fd);

    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        printf("dlopen(/vendor/lib64/libcdsprpc.so) failed: %s\n", dlerror());
        lib = dlopen("libcdsprpc.so", RTLD_NOW);
        if (!lib) {
            printf("dlopen(libcdsprpc.so) failed: %s\n", dlerror());
            return 1;
        }
    }
    printf("Loaded libcdsprpc.so: %p\n", lib);

    pfn_remote_session_control rsc = (pfn_remote_session_control)dlsym(lib, "remote_session_control");
    pfn_remote_handle_control rhc = (pfn_remote_handle_control)dlsym(lib, "remote_handle_control");
    pfn_remote_handle64_open rh64_open = (pfn_remote_handle64_open)dlsym(lib, "remote_handle64_open");
    pfn_remote_handle64_close rh64_close = (pfn_remote_handle64_close)dlsym(lib, "remote_handle64_close");
    pfn_rpcmem_init r_init = (pfn_rpcmem_init)dlsym(lib, "rpcmem_init");
    pfn_rpcmem_alloc r_alloc = (pfn_rpcmem_alloc)dlsym(lib, "rpcmem_alloc");
    pfn_rpcmem_free r_free = (pfn_rpcmem_free)dlsym(lib, "rpcmem_free");
    pfn_rpcmem_to_fd r_to_fd = (pfn_rpcmem_to_fd)dlsym(lib, "rpcmem_to_fd");

    printf("Symbols: rsc=%p rhc=%p rh64_open=%p rpcmem_alloc=%p\n", rsc, rhc, rh64_open, r_alloc);

    if (rhc) {
        const char *attr_names[] = {
            "DOMAIN_SUPPORT", "UNSIGNED_PD_SUPPORT", "HVX_SUPPORT_64B", "HVX_SUPPORT_128B",
            "VTCM_PAGE", "VTCM_COUNT", "ARCH_VER", "HMX_SUPPORT_DEPTH",
            "HMX_SUPPORT_SPATIAL", "ASYNC_FASTRPC_SUPPORT", "STATUS_NOTIFICATION_SUPPORT",
            "FASTRPC_MAX_DSP_ATTRIBUTES"
        };
        printf("\n--- CDSP Capabilities (remote_handle_control) ---\n");
        for (uint32_t id = 0; id < 11; id++) {
            struct remote_dsp_capability cap = { CDSP_DOMAIN_ID, id, 0 };
            int rc = rhc(HC_DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
            printf("  attr[%u] %-28s: rc=0x%x cap=0x%x (%u)\n", id, attr_names[id], rc, cap.capability, cap.capability);
        }
    }

    if (rsc) {
        struct remote_rpc_control_unsigned_module data = { CDSP_DOMAIN_ID, 1 };
        int rc = rsc(2, &data, sizeof(data)); // DSPRPC_CONTROL_UNSIGNED_MODULE = 2
        printf("\nremote_session_control(UNSIGNED_MODULE=2, CDSP, 1): rc=0x%x\n", rc);
    }

    if (r_init && r_alloc && r_free && r_to_fd) {
        r_init();
        void *buf = r_alloc(25, 1, 4096); // RPCMEM_HEAP_ID_SYSTEM=25, RPCMEM_DEFAULT_FLAGS=1
        printf("rpcmem_alloc(4096): ptr=%p fd=%d\n", buf, buf ? r_to_fd(buf) : -1);
        if (buf) r_free(buf);
    }

    if (rh64_open) {
        uint64_t h = 0;
        // Try opening the built-in fastrpc_shell / nonexistent skel to see if unsigned PD spawns!
        int rc = rh64_open("file:///libnonexistent_test_skel.so?test_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
        printf("remote_handle64_open(dummy unsigned PD on cdsp): rc=0x%x h=0x%llx\n", rc, (unsigned long long)h);
        if (rc == 0 && rh64_close) rh64_close(h);
    }

    return 0;
}
