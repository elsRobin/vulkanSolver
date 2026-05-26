/*---------------------------------------------------------------------------*\
  vulkanStandalone.C — Global instance definitions for standalone stubs

  Provides ONE-TIME definitions for global objects declared in vulkanStandalone.H:
    - Foam_Info_Instance (stdout via cout, used by #define Info)
    - Foam_Sout_Instance  (null output stream, used by Foam::Sout)

  Exactly ONE .C file must define VULKAN_STANDALONE and include this.
\*---------------------------------------------------------------------------*/

#ifdef VULKAN_STANDALONE
#include "vulkan_standalone.hpp"

// Global stdout wrapper — provides the global Info output stream
// The #define Info Foam_Info_Instance in vulkanStandalone.H expands all
// uses of bare "Info" to "Foam_Info_Instance", which is this object.
class Foam_StdoutStream : public Foam::Ostream
{
public:
    // Flush on destruction (cout is already flushed)
    ~Foam_StdoutStream()
    {
        std::cout << oss_.str();
    }
};

// The global instance — "extern Foam::Ostream Foam_Info_Instance" is in
// vulkanStandalone.H; this definition satisfies it.
Foam_StdoutStream Foam_StdoutStream_Instance;
Foam::Ostream& Foam_Info_Instance = Foam_StdoutStream_Instance;

// Foam::Sout = null output stream
class Foam_SoutNull : public Foam::Sout
{
public:
    template<class T>
    Foam_SoutNull& operator<<(const T&) { return *this; }
    Foam_SoutNull& operator<<(Foam::Ostream& (*)(Foam::Ostream&)) { return *this; }
    Foam_SoutNull& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
};

Foam_SoutNull Foam_SoutNull_Instance;
Foam::Sout& Foam::Sout = Foam_SoutNull_Instance;

