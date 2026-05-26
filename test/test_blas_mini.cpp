// testBLAS_mini.C — 最小 BLAS 测试（只测 copy + dot）
#include <vulkan/vulkan.h>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <random>
#include <fstream>

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice gpu = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    bool init() {
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "BLAS_mini";
        ai.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        vkCreateInstance(&ici, nullptr, &inst);
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> gs(n);
        vkEnumeratePhysicalDevices(inst, &n, gs.data());
        gpu = gs[0];
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        float qp = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0; qci.queueCount = 1; qci.pQueuePriorities = &qp;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        vkCreateDevice(gpu, &dci, nullptr, &dev);
        vkGetDeviceQueue(dev, 0, 0, &q);
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.queueFamilyIndex = 0;
        vkCreateCommandPool(dev, &cpci, nullptr, &cp);
        return true;
    }
    VkCommandBuffer cmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cp; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
        VkCommandBuffer c; vkAllocateCommandBuffers(dev, &ai, &c);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(c, &bi); return c;
    }
    bool submit(VkCommandBuffer c) {
        vkEndCommandBuffer(c);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1; si.pCommandBuffers = &c;
        vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE); vkQueueWaitIdle(q);
        vkFreeCommandBuffers(dev, cp, 1, &c); return true;
    }
};

struct Buf {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    bool create(Ctx& c, VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags) {
        VkBufferCreateInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = sz; bi.usage = usage;
        vkCreateBuffer(c.dev, &bi, nullptr, &buf);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(c.dev, buf, &mr);
        uint32_t mt = ~0u;
        for(uint32_t i=0;i<c.mp.memoryTypeCount;i++)
            if((mr.memoryTypeBits&(1u<<i))&&(c.mp.memoryTypes[i].propertyFlags&flags)==flags){mt=i;break;}
        if(mt==~0u) return false;
        VkMemoryAllocateInfo ai{}; ai.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize=mr.size; ai.memoryTypeIndex=mt;
        vkAllocateMemory(c.dev,&ai,nullptr,&mem);
        vkBindBufferMemory(c.dev,buf,mem,0); return true;
    }
    void upload(Ctx& c, const void* d, VkDeviceSize sz) {
        Buf s; s.create(c,sz,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        void* m; vkMapMemory(c.dev,s.mem,0,sz,0,&m); memcpy(m,d,(size_t)sz); vkUnmapMemory(c.dev,s.mem);
        VkCommandBuffer cmd=c.cmd(); VkBufferCopy cc{0,0,sz}; vkCmdCopyBuffer(cmd,s.buf,buf,1,&cc); c.submit(cmd);
        vkDestroyBuffer(c.dev,s.buf,nullptr); vkFreeMemory(c.dev,s.mem,nullptr);
    }
    void download(Ctx& c, void* d, VkDeviceSize sz) {
        Buf s; s.create(c,sz,VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkCommandBuffer cmd=c.cmd(); VkBufferCopy cc{0,0,sz}; vkCmdCopyBuffer(cmd,buf,s.buf,1,&cc); c.submit(cmd);
        void* m; vkMapMemory(c.dev,s.mem,0,sz,0,&m); memcpy(d,m,(size_t)sz); vkUnmapMemory(c.dev,s.mem);
        vkDestroyBuffer(c.dev,s.buf,nullptr); vkFreeMemory(c.dev,s.mem,nullptr);
    }
};

std::vector<char> loadSPV(const char* p) {
    std::ifstream f(p,std::ios::binary|std::ios::ate); if(!f) return {};
    size_t sz=f.tellg(); f.seekg(0); std::vector<char> c(sz); f.read(c.data(),sz); return c;
}
VkShaderModule mkSM(VkDevice d, const std::vector<char>& c) {
    VkShaderModule m; VkShaderModuleCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize=c.size(); ci.pCode=reinterpret_cast<const uint32_t*>(c.data());
    vkCreateShaderModule(d,&ci,nullptr,&m); return m;
}
VkDescriptorSetLayout mkDSL(VkDevice d, int nb) {
    std::vector<VkDescriptorSetLayoutBinding> b(nb);
    for(int i=0;i<nb;i++){
        b[i].binding=(uint32_t)i; b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount=1; b[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount=(uint32_t)nb; ci.pBindings=b.data(); VkDescriptorSetLayout dsl;
    vkCreateDescriptorSetLayout(d,&ci,nullptr,&dsl); return dsl;
}
VkPipelineLayout mkPL(VkDevice d, VkDescriptorSetLayout dsl, uint32_t pcb) {
    VkPushConstantRange pcr{}; pcr.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT; pcr.offset=0; pcr.size=pcb;
    VkPipelineLayoutCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ci.setLayoutCount=1; ci.pSetLayouts=&dsl; ci.pushConstantRangeCount=1; ci.pPushConstantRanges=&pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(d,&ci,nullptr,&pl); return pl;
}
VkPipeline mkPipe(VkDevice d, VkShaderModule sm, VkPipelineLayout pl) {
    VkPipelineShaderStageCreateInfo sc{}; sc.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    sc.stage=VK_SHADER_STAGE_COMPUTE_BIT; sc.module=sm; sc.pName="main";
    VkComputePipelineCreateInfo ci{}; ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage=sc; ci.layout=pl;
    VkPipeline p; vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&ci,nullptr,&p); return p;
}

int main() {
    const int N = 100000;
    int passed = 0, failed = 0;
    Ctx c; c.init();

    // Push constant structs (defined at function scope for C++11 compat)
    struct Push2{uint32_t n; float a;};
    struct Push3{uint32_t n; float a; float b;};
    std::cout << "Vulkan OK, N=" << N << "\n";

    // Load SPV
    auto cpy = loadSPV("shaders/blas_copy.spv");
    auto d1  = loadSPV("shaders/blas_dot_pass1.spv");
    auto d2  = loadSPV("shaders/blas_dot_pass2.spv");
    VkShaderModule mCpy=mkSM(c.dev,cpy), mD1=mkSM(c.dev,d1), mD2=mkSM(c.dev,d2);

    // DSL + PL
    VkDescriptorSetLayout dsl2 = mkDSL(c.dev,2);
    VkDescriptorSetLayout dsl3 = mkDSL(c.dev,3);
    VkPipelineLayout plCpy = mkPL(c.dev,dsl2,4);
    VkPipelineLayout plD1  = mkPL(c.dev,dsl3,4);
    VkPipelineLayout plD2  = mkPL(c.dev,dsl2,4);
    VkPipeline pCpy=mkPipe(c.dev,mCpy,plCpy), pD1=mkPipe(c.dev,mD1,plD1), pD2=mkPipe(c.dev,mD2,plD2);

    // Descriptor pool
    VkDescriptorPoolSize ps{}; ps.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; ps.descriptorCount=64;
    VkDescriptorPoolCreateInfo dpci{}; dpci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets=16; dpci.poolSizeCount=1; dpci.pPoolSizes=&ps;
    VkDescriptorPool dp; vkCreateDescriptorPool(c.dev,&dpci,nullptr,&dp);

    // Dot scratch
    uint32_t nWG=(N+255)/256;
    Buf dotP, dotR;
    dotP.create(c,nWG*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    dotR.create(c,sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

    // Random data
    std::mt19937 rnd(42); std::uniform_real_distribution<float> D(-1,1);
    std::vector<float> X(N), Y(N), YR(N);
    for(auto& v:X) v=D(rnd); for(auto& v:Y) v=D(rnd);

    // ===== TEST 1: copy =====
    std::cout << "Test 1: copy...\n";
    Buf bx,by; bx.create(c,N*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    by.create(c,N*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    bx.upload(c,X.data(),N*sizeof(float));

    VkDescriptorSet ds1; VkDescriptorSetAllocateInfo ai{}; ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool=dp; ai.descriptorSetCount=1; ai.pSetLayouts=&dsl2;
    vkAllocateDescriptorSets(c.dev,&ai,&ds1);
    VkDescriptorBufferInfo i1a{bx.buf,0,VK_WHOLE_SIZE}, i1b{by.buf,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet w1[2]{};
    w1[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w1[0].dstSet=ds1; w1[0].dstBinding=0;
    w1[0].descriptorCount=1; w1[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w1[0].pBufferInfo=&i1a;
    w1[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w1[1].dstSet=ds1; w1[1].dstBinding=1;
    w1[1].descriptorCount=1; w1[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w1[1].pBufferInfo=&i1b;
    vkUpdateDescriptorSets(c.dev,2,w1,0,nullptr);
    uint32_t n=N;
    VkCommandBuffer cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pCpy);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,plCpy,0,1,&ds1,0,nullptr);
    vkCmdPushConstants(cmd,plCpy,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&n);
    vkCmdDispatch(cmd,(N+255)/256,1,1); c.submit(cmd);
    by.download(c,Y.data(),N*sizeof(float));
    int bad=0; float me=0; for(int i=0;i<N;i++){float e=std::abs(X[i]-Y[i]); if(e>1e-3f) bad++; me=std::max(me,e);}
    std::cout << (bad==0?"  [PASS]":"  [FAIL]") << " copy bad="<<bad<<" maxErr="<<me<<"\n";
    if(bad==0) passed++; else failed++;
    vkFreeDescriptorSets(c.dev,dp,1,&ds1);

    // ===== TEST 2: dot =====
    std::cout << "Test 2: dot...\n";
    bx.upload(c,X.data(),N*sizeof(float)); by.upload(c,Y.data(),N*sizeof(float));
    VkDescriptorSet dsD1; ai.descriptorPool=dp; ai.pSetLayouts=&dsl3;
    vkAllocateDescriptorSets(c.dev,&ai,&dsD1);
    VkDescriptorBufferInfo iDa{bx.buf,0,VK_WHOLE_SIZE}, iDb{by.buf,0,VK_WHOLE_SIZE}, iDc{dotP.buf,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet wD1[3]{};
    for(int t=0;t<3;t++){wD1[t].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wD1[t].dstSet=dsD1; wD1[t].dstBinding=(uint32_t)t;
        wD1[t].descriptorCount=1; wD1[t].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;}
    wD1[0].pBufferInfo=&iDa; wD1[1].pBufferInfo=&iDb; wD1[2].pBufferInfo=&iDc;
    vkUpdateDescriptorSets(c.dev,3,wD1,0,nullptr);
    cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pD1);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,plD1,0,1,&dsD1,0,nullptr);
    vkCmdPushConstants(cmd,plD1,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&n);
    vkCmdDispatch(cmd,nWG,1,1); c.submit(cmd);
    // Barrier
    VkCommandBuffer cmdB=c.cmd(); VkMemoryBarrier mb{}; mb.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmdB,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
    c.submit(cmdB);
    // Pass2
    VkDescriptorSet dsD2; ai.pSetLayouts=&dsl2; vkAllocateDescriptorSets(c.dev,&ai,&dsD2);
    VkDescriptorBufferInfo i2a{dotP.buf,0,VK_WHOLE_SIZE}, i2b{dotR.buf,0,VK_WHOLE_SIZE};
    VkWriteDescriptorSet wD2[2]{};
    wD2[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wD2[0].dstSet=dsD2; wD2[0].dstBinding=0;
    wD2[0].descriptorCount=1; wD2[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wD2[0].pBufferInfo=&i2a;
    wD2[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wD2[1].dstSet=dsD2; wD2[1].dstBinding=1;
    wD2[1].descriptorCount=1; wD2[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wD2[1].pBufferInfo=&i2b;
    vkUpdateDescriptorSets(c.dev,2,wD2,0,nullptr);
    uint32_t np=nWG;
    VkCommandBuffer cmd2=c.cmd(); vkCmdBindPipeline(cmd2,VK_PIPELINE_BIND_POINT_COMPUTE,pD2);
    vkCmdBindDescriptorSets(cmd2,VK_PIPELINE_BIND_POINT_COMPUTE,plD2,0,1,&dsD2,0,nullptr);
    vkCmdPushConstants(cmd2,plD2,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&np);
    vkCmdDispatch(cmd2,1,1,1); c.submit(cmd2);
    float gpuDot; dotR.download(c,&gpuDot,sizeof(float));
    double cpuDot=0; for(int i=0;i<N;i++) cpuDot+=(double)X[i]*(double)Y[i];
    float re=(float)std::abs(cpuDot-gpuDot)/std::abs(cpuDot);
    std::cout << (re<1e-2f?"  [PASS]":"  [FAIL]") << " dot cpu="<<cpuDot<<" gpu="<<gpuDot<<" relErr="<<re<<"\n";
    if(re<1e-2f) passed++; else failed++;
    vkFreeDescriptorSets(c.dev,dp,1,&dsD1); vkFreeDescriptorSets(c.dev,dp,1,&dsD2);

    // ===== TEST 3: scale (y = alpha * x) =====
    std::cout << "Test 3: scale...\n";
    {
        auto scSPV = loadSPV("shaders/blas_scale.spv");
        VkShaderModule mSc = mkSM(c.dev, scSPV);
        VkPipelineLayout plSc = mkPL(c.dev, dsl2, 8);  // push: uint n + float alpha = 8 bytes
        VkPipeline pSc = mkPipe(c.dev, mSc, plSc);
        std::vector<float> Xs(N); for(auto&v:Xs) v=D(rnd);
        bx.upload(c, Xs.data(), N*sizeof(float));
        VkDescriptorSet ds; ai.descriptorPool=dp; ai.pSetLayouts=&dsl2;
        vkAllocateDescriptorSets(c.dev,&ai,&ds);
        VkDescriptorBufferInfo ia{bx.buf,0,VK_WHOLE_SIZE}, ib{by.buf,0,VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2]{};
        w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet=ds; w[0].dstBinding=0;
        w[0].descriptorCount=1; w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo=&ia;
        w[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet=ds; w[1].dstBinding=1;
        w[1].descriptorCount=1; w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo=&ib;
        vkUpdateDescriptorSets(c.dev,2,w,0,nullptr);
        Push2 p2{(uint32_t)N, 2.5f};
        cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pSc);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,plSc,0,1,&ds,0,nullptr);
        vkCmdPushConstants(cmd,plSc,VK_SHADER_STAGE_COMPUTE_BIT,0,8,&p2);
        vkCmdDispatch(cmd,(N+255)/256,1,1); c.submit(cmd);
        std::vector<float> Ys(N); by.download(c,Ys.data(),N*sizeof(float));
        bad=0; me=0; for(int i=0;i<N;i++){float e=std::abs(2.5f*Xs[i]-Ys[i]); if(e>1e-3f)bad++; me=std::max(me,e);}
        std::cout << (bad==0?"  [PASS]":"  [FAIL]") << " scale bad="<<bad<<" maxErr="<<me<<"\n";
        if(bad==0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev,dp,1,&ds);
        vkDestroyPipeline(c.dev,pSc,nullptr); vkDestroyPipelineLayout(c.dev,plSc,nullptr);
        vkDestroyShaderModule(c.dev,mSc,nullptr);
    }

    // ===== TEST 4: axpy (y = y + alpha * x) =====
    std::cout << "Test 4: axpy...\n";
    {
        auto spv = loadSPV("shaders/blas_axpy.spv");
        VkShaderModule m = mkSM(c.dev, spv);
        VkPipelineLayout pl = mkPL(c.dev, dsl2, 8);
        VkPipeline p = mkPipe(c.dev, m, pl);
        std::vector<float> Xa(N), Ya(N); for(auto&v:Xa) v=D(rnd); for(auto&v:Ya) v=D(rnd);
        bx.upload(c,Xa.data(),N*sizeof(float)); by.upload(c,Ya.data(),N*sizeof(float));
        VkDescriptorSet ds; ai.descriptorPool=dp; ai.pSetLayouts=&dsl2;
        vkAllocateDescriptorSets(c.dev,&ai,&ds);
        VkDescriptorBufferInfo ia{bx.buf,0,VK_WHOLE_SIZE}, ib{by.buf,0,VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2]{};
        w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet=ds; w[0].dstBinding=0;
        w[0].descriptorCount=1; w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo=&ia;
        w[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet=ds; w[1].dstBinding=1;
        w[1].descriptorCount=1; w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo=&ib;
        vkUpdateDescriptorSets(c.dev,2,w,0,nullptr);
        Push2 p2{(uint32_t)N, 3.7f};
        cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);
        vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,8,&p2);
        vkCmdDispatch(cmd,(N+255)/256,1,1); c.submit(cmd);
        std::vector<float> Yr(N); by.download(c,Yr.data(),N*sizeof(float));
        bad=0; me=0; for(int i=0;i<N;i++){float e=std::abs((Ya[i]+3.7f*Xa[i])-Yr[i]); if(e>1e-3f)bad++; me=std::max(me,e);}
        std::cout << (bad==0?"  [PASS]":"  [FAIL]") << " axpy bad="<<bad<<" maxErr="<<me<<"\n";
        if(bad==0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev,dp,1,&ds);
        vkDestroyPipeline(c.dev,p,nullptr); vkDestroyPipelineLayout(c.dev,pl,nullptr);
        vkDestroyShaderModule(c.dev,m,nullptr);
    }

    // ===== TEST 5: add (y = alpha*x + beta*y) =====
    std::cout << "Test 5: add...\n";
    {
        auto spv = loadSPV("shaders/blas_add.spv");
        VkShaderModule m = mkSM(c.dev, spv);
        VkPipelineLayout pl = mkPL(c.dev, dsl2, 12);  // uint n + float alpha + float beta = 12 bytes
        VkPipeline p = mkPipe(c.dev, m, pl);
        std::vector<float> Xa(N), Ya(N); for(auto&v:Xa) v=D(rnd); for(auto&v:Ya) v=D(rnd);
        bx.upload(c,Xa.data(),N*sizeof(float)); by.upload(c,Ya.data(),N*sizeof(float));
        VkDescriptorSet ds; ai.descriptorPool=dp; ai.pSetLayouts=&dsl2;
        vkAllocateDescriptorSets(c.dev,&ai,&ds);
        VkDescriptorBufferInfo ia{bx.buf,0,VK_WHOLE_SIZE}, ib{by.buf,0,VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2]{};
        w[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[0].dstSet=ds; w[0].dstBinding=0;
        w[0].descriptorCount=1; w[0].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo=&ia;
        w[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[1].dstSet=ds; w[1].dstBinding=1;
        w[1].descriptorCount=1; w[1].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[1].pBufferInfo=&ib;
        vkUpdateDescriptorSets(c.dev,2,w,0,nullptr);
        Push3 p3{(uint32_t)N, 1.5f, 0.5f};
        cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);
        vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,12,&p3);
        vkCmdDispatch(cmd,(N+255)/256,1,1); c.submit(cmd);
        std::vector<float> Yr(N); by.download(c,Yr.data(),N*sizeof(float));
        bad=0; me=0; for(int i=0;i<N;i++){float e=std::abs((1.5f*Xa[i]+0.5f*Ya[i])-Yr[i]); if(e>1e-3f)bad++; me=std::max(me,e);}
        std::cout << (bad==0?"  [PASS]":"  [FAIL]") << " add bad="<<bad<<" maxErr="<<me<<"\n";
        if(bad==0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev,dp,1,&ds);
        vkDestroyPipeline(c.dev,p,nullptr); vkDestroyPipelineLayout(c.dev,pl,nullptr);
        vkDestroyShaderModule(c.dev,m,nullptr);
    }

    // ===== TEST 6: elementwise mul (z = x * y) =====
    std::cout << "Test 6: elementwise mul...\n";
    {
        auto spv = loadSPV("shaders/blas_elementwise_mul.spv");
        VkShaderModule m = mkSM(c.dev, spv);
        VkPipelineLayout pl = mkPL(c.dev, dsl3, 4);
        VkPipeline p = mkPipe(c.dev, m, pl);
        std::vector<float> Xa(N), Ya(N); for(auto&v:Xa) v=D(rnd); for(auto&v:Ya) v=D(rnd);
        Buf bz; bz.create(c,N*sizeof(float),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        bx.upload(c,Xa.data(),N*sizeof(float)); by.upload(c,Ya.data(),N*sizeof(float));
        VkDescriptorSet ds; ai.descriptorPool=dp; ai.pSetLayouts=&dsl3;
        vkAllocateDescriptorSets(c.dev,&ai,&ds);
        VkDescriptorBufferInfo ia{bx.buf,0,VK_WHOLE_SIZE}, ib{by.buf,0,VK_WHOLE_SIZE}, ic{bz.buf,0,VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[3]{};
        for(int t=0;t<3;t++){w[t].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[t].dstSet=ds; w[t].dstBinding=(uint32_t)t;
            w[t].descriptorCount=1; w[t].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;}
        w[0].pBufferInfo=&ia; w[1].pBufferInfo=&ib; w[2].pBufferInfo=&ic;
        vkUpdateDescriptorSets(c.dev,3,w,0,nullptr);
        cmd=c.cmd(); vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,p);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);
        vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,4,&n);
        vkCmdDispatch(cmd,(N+255)/256,1,1); c.submit(cmd);
        std::vector<float> Zr(N); bz.download(c,Zr.data(),N*sizeof(float));
        bad=0; me=0; for(int i=0;i<N;i++){float e=std::abs(Xa[i]*Ya[i]-Zr[i]); if(e>1e-3f)bad++; me=std::max(me,e);}
        std::cout << (bad==0?"  [PASS]":"  [FAIL]") << " mul bad="<<bad<<" maxErr="<<me<<"\n";
        if(bad==0) passed++; else failed++;
        vkFreeDescriptorSets(c.dev,dp,1,&ds);
        vkDestroyPipeline(c.dev,p,nullptr); vkDestroyPipelineLayout(c.dev,pl,nullptr);
        vkDestroyShaderModule(c.dev,m,nullptr);
    }

    // ===== Summary =====
    std::cout << "\n=== BLAS Level1: " << passed << "/" << (passed+failed) << " passed ===\n";
}
