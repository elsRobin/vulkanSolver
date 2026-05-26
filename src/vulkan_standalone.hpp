/*---------------------------------------------------------------------------*\
  Vulkan Standalone Type Stubs — Full OpenFOAM Compatibility Layer

  Provides complete OpenFOAM type stubs for standalone Windows builds
  without the full OpenFOAM library.

  Included by vulkanSolver.H / vulkanSolver.C / vulkanConfig.H / vulkanConfig.C
  when VULKAN_STANDALONE is defined.

  This header must be included BEFORE any vulkanSolver headers in standalone mode.

  Usage:
    #define VULKAN_STANDALONE
    #include "vulkan_standalone.hpp"
    #include "vulkan_solver.hpp"    // will use stubs instead of standard library headers
\*---------------------------------------------------------------------------*/

#ifndef Foam_VulkanStandalone_H
#define Foam_VulkanStandalone_H

// CRITICAL: Windows headers must be included FIRST (before Vulkan SDK headers)
// to prevent Windows SDK macros (ERROR_, IGNORE, etc.) from conflicting with
// OpenFOAM enum members. Define NOMINMAX to suppress std::max/min macros.
#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    // Undefine conflicting Windows macros that OpenFOAM enum members use
    #ifdef ERROR
        #undef ERROR
    #endif
    #ifdef IGNORE
        #undef IGNORE
    #endif
    #ifdef STRICT
        #undef STRICT
    #endif
#endif

// ============================================================================
// C++ Standard Library Headers
// ============================================================================
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <sstream>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cassert>

// ============================================================================
// OpenFOAM Basic Types
// ============================================================================
namespace Foam {

typedef int32_t  label;
typedef float    scalar;
typedef int64_t  label64;

// ============================================================================
// UList<T> — Non-template base class for Field operations
// Used by LduMatrix::lower()/upper() return types
// ============================================================================
template<class T>
class UList
{
protected:
    std::vector<T> v_;
public:
    typedef T        value_type;
    typedef label    label_type;

    UList() {}
    explicit UList(label n) : v_(n) {}
    UList(label n, const T& val) : v_(n, val) {}

    label size()   const { return static_cast<label>(v_.size()); }
    T*         data()       { return v_.data(); }
    const T*   data() const { return v_.data(); }
    T*         begin()       { return v_.data(); }
    const T*   begin() const { return v_.data(); }
    const T*   cbegin() const { return v_.data(); }
    T*         end()         { return v_.data() + v_.size(); }
    const T*   end()   const { return v_.data() + v_.size(); }
    const T*   cend()  const { return v_.data() + v_.size(); }
    const T& operator[](label i) const { return v_[i]; }
    T&       operator[](label i)       { return v_[i]; }
    void resize(label n) { v_.resize(n); }
    void setSize(label n) { v_.resize(n); }
};

// ============================================================================
// List<T> — OpenFOAM List container (extends std::vector)
// ============================================================================
template<class T>
class List : public UList<T>
{
    using UList<T>::v_;
public:
    using UList<T>::size;
    using UList<T>::operator[];
    using UList<T>::begin;
    using UList<T>::cbegin;
    using UList<T>::end;
    using UList<T>::cend;
    using UList<T>::data;

    List() : UList<T>() {}
    explicit List(label n) : UList<T>(n) {}
    List(label n, const T& val) : UList<T>(n, val) {}

    void resize(label n) { UList<T>::v_.resize(n); }
    void resize(label n, const T& val) { UList<T>::v_.resize(n, val); }
    void setSize(label n) { UList<T>::v_.resize(n); }
    void push_back(const T& v) { UList<T>::v_.push_back(v); }
    void append(const T& v) { UList<T>::v_.push_back(v); }

    // OpenFOAM-style raw pointer access
    const T* cdata() const { return this->data(); }
    T* data() { return this->data(); }

    // Comparison operators
    bool operator==(const List<T>& other) const { return v_ == other.v_; }
    bool operator!=(const List<T>& other) const { return v_ != other.v_; }
};

// ============================================================================
// DynamicList<T> — Resizable list with OpenFOAM-style append/remove
// Used by FaceColoring::color() for saturation tracking
// ============================================================================
template<class T>
class DynamicList
{
    std::vector<T> v_;
    label capacity_;
public:
    DynamicList() : capacity_(0) {}
    explicit DynamicList(label n) { v_.reserve(n); capacity_ = n; }

    void append(const T& val) { v_.push_back(val); }
    void remove(label idx)
    {
        // Remove element at idx: swap with last and pop
        if (idx >= 0 && idx < static_cast<label>(v_.size()))
        {
            std::swap(v_[idx], v_.back());
            v_.pop_back();
        }
    }
    void remove() { if (!v_.empty()) v_.pop_back(); }  // remove last element
    T& last() { return v_.back(); }
    const T& last() const { return v_.back(); }
    void clear() { v_.clear(); }

    label size()  const { return static_cast<label>(v_.size()); }
    T*       begin()       { return v_.data(); }
    const T* begin() const { return v_.data(); }
    T*       end()         { return v_.data() + v_.size(); }
    const T* end()   const { return v_.data() + v_.size(); }

    // OpenFOAM compatibility
    void resize(label n) { v_.resize(n); }
    void resize(label n, const T& val) { v_.resize(n, val); }
    T& operator[](label i) { return v_[i]; }
    const T& operator[](label i) const { return v_[i]; }
};

// ============================================================================
// PtrList<T> — List of object pointers (non-copyable elements)
// Used by VulkanSpMV::stageFaceIdx_ (PtrList<VK_BUFFER_CLASS_NAME>)
// ============================================================================
template<class T>
class PtrList
{
    std::vector<T*> ptrs_;
public:
    PtrList() {}

    ~PtrList()
    {
        for (T* p : ptrs_) delete p;
    }

    // Non-copyable
    PtrList(const PtrList&) = delete;
    PtrList& operator=(const PtrList&) = delete;

    // Movable
    PtrList(PtrList&& other) noexcept : ptrs_(std::move(other.ptrs_)) {}
    PtrList& operator=(PtrList&& other) noexcept
    {
        if (this != &other)
        {
            for (T* p : ptrs_) delete p;
            ptrs_ = std::move(other.ptrs_);
        }
        return *this;
    }

    label size() const { return static_cast<label>(ptrs_.size()); }
    bool empty() const { return ptrs_.empty(); }

    T& operator[](label i) { return *ptrs_[i]; }
    const T& operator[](label i) const { return *ptrs_[i]; }

    void clear()
    {
        for (T* p : ptrs_) delete p;
        ptrs_.clear();
    }

    void setSize(label n)
    {
        if (n > size())
            ptrs_.resize(n, nullptr);
    }

    void set(label i, T* ptr)
    {
        if (i >= static_cast<label>(ptrs_.size()))
            ptrs_.resize(i + 1, nullptr);
        delete ptrs_[i];
        ptrs_[i] = ptr;
    }
};

// ============================================================================
// Type aliases
// ============================================================================
typedef List<scalar>   scalarField;
typedef List<label>    labelList;
typedef UList<scalar>  scalarUList;
typedef UList<label>   labelUList;

// ============================================================================
// word — OpenFOAM string identifier (like std::string)
// ============================================================================
class word : public std::string
{
public:
    word() : std::string() {}
    word(const char* s) : std::string(s) {}
    word(const std::string& s) : std::string(s) {}
    word(const word& w) : std::string(w) {}
    word(word&& w) noexcept : std::string(std::move(w)) {}

    word& operator=(const word& w) { std::string::operator=(w); return *this; }
    word& operator=(const char* s) { std::string::operator=(s); return *this; }
    word& operator=(const std::string& s) { std::string::operator=(s); return *this; }

    // Hash function (FOAMhash54 compatible)
    unsigned int hash() const
    {
        unsigned int h = 0;
        for (char c : *this) { h = 5 * h + static_cast<unsigned char>(c); }
        return h;
    }
};

// ============================================================================
// fileName — OpenFOAM file/path name
// ============================================================================
class fileName : public std::string
{
public:
    fileName() : std::string() {}
    fileName(const char* s) : std::string(s) {}
    fileName(const std::string& s) : std::string(s) {}

    fileName& operator=(const char* s) { std::string::operator=(s); return *this; }
    fileName& operator=(const std::string& s) { std::string::operator=(s); return *this; }

    // Concatenation
    fileName& operator/=(const fileName& other)
    {
        if (!empty() && back() != '/' && back() != '\\' && !other.empty() && other.front() != '/')
            push_back('/');
        *this += other;
        return *this;
    }

    fileName operator/(const fileName& other) const
    {
        fileName res(*this);
        res /= other;
        return res;
    }

    bool empty() const { return std::string::empty(); }
    char back() const { return std::string::back(); }
    void push_back(char c) { std::string::push_back(c); }
    char front() const { return std::string::front(); }
};

// ============================================================================
// Ostream — OpenFOAM output stream base class
// Mirrors OpenFOAM's Ostream interface for Info << x << endl;
// ============================================================================
class Ostream
{
public:
    virtual ~Ostream() {}

    // Formatted output operators
    template<class T>
    Ostream& operator<<(const T& val)
    {
        oss_ << val;
        return *this;
    }

    // Manipulators
    Ostream& operator<<(Ostream& (*fn)(Ostream&)) { return fn(*this); }
    Ostream& operator<<(std::ostream& (*fn)(std::ostream&)) { return fn(oss_), *this; }

    std::string str() const { return oss_.str(); }

protected:
    std::ostringstream oss_;
};

// Stream manipulators (mirror OpenFOAM)
inline Ostream& endl(Ostream& os) { os << '\n' << std::flush; return os; }
inline Ostream& nl(Ostream& os) { os << '\n'; return os; }

// ============================================================================
// Sout — Null output stream (discards everything)
// Used by vulkanConfig for optional output
// ============================================================================
class Sout : public Ostream
{
public:
    template<class T>
    Sout& operator<<(const T&) { return *this; }
    Sout& operator<<(Ostream& (*)(Ostream&)) { return *this; }
    Sout& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
};

// Foam::Sout — null output stream (defined in vulkanStandalone.C)
// ============================================================================
// token — OpenFOAM input token (minimal stub)
// ============================================================================
class token
{
public:
    enum tokenType { NULL_TOKEN, WORD, STRING, LABEL, FLOAT, LABEL64, FLOAT64, PUNCTUATION };

    token() : type_(NULL_TOKEN) {}
    token(const word& w) : type_(WORD), word_(w) {}
    explicit token(label v) : type_(LABEL), label_(v) {}
    explicit token(scalar v) : type_(FLOAT), scalar_(v) {}

    tokenType type() const { return type_; }
    bool ok() const { return type_ != NULL_TOKEN; }

    const word& wordToken()   const { return word_; }
    label        labelToken() const { return label_; }
    scalar       scalarToken() const { return scalar_; }

private:
    tokenType type_;
    word      word_;
    label     label_;
    scalar    scalar_;
};

// ============================================================================
// cpuTime — Wall-clock timing (mirrors OpenFOAM's cpuTime)
// Used by vulkanSolver.C for GPU timing output
// ============================================================================
class cpuTime
{
    double start_;
public:
    cpuTime() : start_(currentTime()) {}

    // Elapsed wall-clock time since construction (seconds)
    double elapsedTime() const { return currentTime() - start_; }

    // Current wall-clock time (seconds since epoch)
    static double currentTime()
    {
        #ifdef _WIN32
            LARGE_INTEGER freq, count;
            QueryPerformanceFrequency(&freq);
            QueryPerformanceCounter(&count);
            return static_cast<double>(count.QuadPart) /
                   static_cast<double>(freq.QuadPart);
        #else
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            return ts.tv_sec + 1e-9 * ts.tv_nsec;
        #endif
    }
};

// ============================================================================
// lduAddressing — Face → cell owner/neighbour addressing
// Core dependency of vulkanSolver.H (LduMatrix mesh() -> lduAddr())
// ============================================================================
class lduAddressing
{
    labelList lowerAddr_;
    labelList upperAddr_;
    label     nInternalFaces_;
public:
    lduAddressing() : nInternalFaces_(0) {}

    // Construct from raw owner/neighbour arrays
    lduAddressing(const label* owner, const label* neighbour, label nFaces)
        : lowerAddr_(nFaces), upperAddr_(nFaces), nInternalFaces_(nFaces)
    {
        for (label f = 0; f < nFaces; f++)
        {
            lowerAddr_[f] = owner[f];
            upperAddr_[f] = neighbour[f];
        }
    }

    // Construct from Foam::labelList
    lduAddressing(const labelList& owner, const labelList& neighbour)
        : lowerAddr_(owner), upperAddr_(neighbour), nInternalFaces_(owner.size())
    {}

    const labelList& lowerAddr() const { return lowerAddr_; }
    const labelList& upperAddr() const { return upperAddr_; }
    const labelUList& lowerAddrU() const { return lowerAddr_; }
    const labelUList& upperAddrU() const { return upperAddr_; }
    label size() const { return nInternalFaces_; }

    void setOwnerNeighbour(const labelList& owner, const labelList& neighbour)
    {
        lowerAddr_ = owner;
        upperAddr_ = neighbour;
        nInternalFaces_ = owner.size();
    }
};

// ============================================================================
// vector — 3D geometric vector (mirrors OpenFOAM Vector<scalar>)
// Needed by vulkanSolver.H comments and vector-related operations
// ============================================================================
template<class Cmpt>
class Vector
{
    Cmpt v_[3];
public:
    Vector() { v_[0] = v_[1] = v_[2] = Cmpt(0); }
    Vector(Cmpt x, Cmpt y, Cmpt z) { v_[0] = x; v_[1] = y; v_[2] = z; }

    Cmpt x() const { return v_[0]; }
    Cmpt y() const { return v_[1]; }
    Cmpt z() const { return v_[2]; }

    Cmpt& x() { return v_[0]; }
    Cmpt& y() { return v_[1]; }
    Cmpt& z() { return v_[2]; }

    Cmpt operator[](label i) const { return v_[i]; }
    Cmpt& operator[](label i) { return v_[i]; }
};

typedef Vector<scalar> vector;
typedef Vector<label>  labelVector;

// Foam::string — OpenFOAM string type (alias for std::string)
// Used by vulkanConfig.C (Foam::string line)
typedef std::string string;

// ============================================================================
// LduMatrix<Type,DType,LUType> — Sparse LDU matrix
// Core dependency of vulkanSolver.H (LduToCsrConverter::build takes this)
// ============================================================================
template<class Type, class DType, class LUType>
class LduMatrix
{
public:
    // Diagonal (cell-centered)
    List<DType>       diag_;
    // Lower off-diagonal (faces: Apsi[owner] -= L[face] * psi[neighbour])
    List<LUType>      lower_;
    // Upper off-diagonal (faces: Apsi[neighbour] -= U[face] * psi[owner])
    List<LUType>      upper_;
    // Mesh addressing
    const lduAddressing* addr_;

    LduMatrix()
        : addr_(nullptr)
    {}

    // Construct with given addressing
    explicit LduMatrix(const lduAddressing& addr)
        : lower_(addr.size()), upper_(addr.size()), addr_(&addr)
    {
        diag_.resize(addr.size()); // nCells
    }

    // For standalone: construct with owner/neighbour arrays
    LduMatrix(const labelList& owner, const labelList& neighbour)
        : lower_(owner.size()), upper_(owner.size())
    {
        addr_ = nullptr; // Will be set separately
        lduAddressing* a = new lduAddressing(owner, neighbour);
        addr_ = a;
        diag_.resize(owner.size() + 1); // approximate nCells
    }

    ~LduMatrix()
    {
        // Don't delete addr_ if it's borrowed
    }

    // Borrow addressing from external source
    void setAddressing(const lduAddressing& addr)
    {
        addr_ = &addr;
        lower_.resize(addr.size());
        upper_.resize(addr.size());
    }

    // Matrix coefficients
    scalarField&       diag()       { return diag_; }
    const scalarField& diag() const { return diag_; }
    UList<LUType>&       lower()       { return lower_; }
    const UList<LUType>& lower() const { return lower_; }
    UList<LUType>&       upper()       { return upper_; }
    const UList<LUType>& upper() const { return upper_; }

    // Mesh addressing (returns null addr if not set)
    // Note: addr_ is const, so both const and non-const versions return const ref
    const lduAddressing& mesh() const
    {
        static lduAddressing nullAddr;
        return addr_ ? *addr_ : nullAddr;
    }
    // Non-const version: for API compatibility, returns const ref
    const lduAddressing& mesh()
    {
        static lduAddressing nullAddr;
        return addr_ ? *addr_ : nullAddr;
    }
};

// ============================================================================
// Utility functions (mirrors OpenFOAM globals)
// ============================================================================

// File existence check
inline bool isFile(const fileName& path)
{
    if (path.empty()) return false;
    std::ifstream f(path.c_str());
    return f.good();
}

// File existence check (char* version)
inline bool isFile(const char* path)
{
    if (!path || !path[0]) return false;
    std::ifstream f(path);
    return f.good();
}

// Non-member operator/ for string literal + fileName concatenation
// (C++ cannot chain implicit conversions through std::string on both sides
//  when using the member operator/, so this resolves the ambiguity)
inline fileName operator/(const char* a, const fileName& b)
{
    return fileName(a) / b;
}

} // namespace Foam

// ============================================================================
// Global I/O instances and macros (at global scope)
// These MUST match what vulkanSolver.C expects from OpenFOAM
// ============================================================================

// Foam_Info_Instance — stdout wrapper; defined in vulkanSolver.C
// #define Info expands to Foam_Info_Instance (OpenFOAM-compatible macro)
// Usage in vulkanSolver.C: Info << "msg" << endl;
extern Foam::Ostream& Foam_Info_Instance;
#define Info Foam_Info_Instance

// Foam::endl = flush + newline
// (endl is already defined as Foam::endl(Ostream&) in Foam namespace)

// Foam::max — std::max with Foam types
template<class T>
inline const T& max(const T& a, const T& b) { return a > b ? a : b; }
template<class T>
inline T max(const T& a) { return a; }

// Foam::min — std::min with Foam types
template<class T>
inline const T& min(const T& a, const T& b) { return a < b ? a : b; }

// Foam::cmax — component-wise max
template<class T>
inline T cmax(const T& a) { return a; }

// Foam::cmax — component-wise max (vector version)
template<class T>
inline Foam::Vector<T> cmax(const Foam::Vector<T>& a, const Foam::Vector<T>& b)
{
    return Foam::Vector<T>(
        max(a.x(), b.x()),
        max(a.y(), b.y()),
        max(a.z(), b.z()));
}

#endif // Foam_VulkanStandalone_H

// ************************************************************************* //
