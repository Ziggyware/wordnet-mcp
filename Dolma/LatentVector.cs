using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;

namespace WordNetMcp.Dolma;


using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

public static class LatentVectorExtensions
{
    public static double[] ToManagedArray(this LatentVector v)
    {
        var arr = new double[300];
        unsafe
        {
            fixed (double* p = arr)
                NativeMemory.Copy(v.Ptr, p, 300 * sizeof(double));
        }
        return arr;
    }

    public static (double[] real, double[] imag) ToManagedArrays(this LatentVectorComplex z)
    {
        return (z.Real.ToManagedArray(), z.Imaginary.ToManagedArray());
    }


}
public unsafe static class VectorEngineDouble
{
    private const int VectorSize256 = 4; // Vector256 holds exactly 4 doubles (64 bits * 4 = 256 bits)
    private const int UnrollFactor = 4;  // 4x unrolling matches the execution pipeline depth for 64-bit FMA


    /// <summary>
    /// Computes dot product for 300-dimensional double-precision embedding vectors.
    /// Requirements: Input pointers must be 64-byte aligned via NativeMemory.AlignedAlloc.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double ComputeDotProduct300(double* a, double* b)
    {
        // 300 dimensions / 4 doubles per register = 75 register loads total.
        // Unroll factor of 4 processes 16 doubles (128 bytes) per main loop iteration.
        // 300 = (16 * 18) + 12. Main loop runs 18 times, processing 288 elements.

        Vector256<double> acc0 = Vector256<double>.Zero;
        Vector256<double> acc1 = Vector256<double>.Zero;
        Vector256<double> acc2 = Vector256<double>.Zero;
        Vector256<double> acc3 = Vector256<double>.Zero;

        int i = 0;

        // Main vectorized loop: 18 iterations x 16 elements = 288 elements
        for (; i < 288; i += 16)
        {
            // Prefetch lines (64 bytes each). i + 32 elements = 256 bytes ahead.
            System.Runtime.Intrinsics.X86.Avx.Prefetch0(a + i + 32);
            System.Runtime.Intrinsics.X86.Avx.Prefetch0(b + i + 32);

            // AVX2 Aligned Loads + FMA3
            acc0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i), Avx.LoadAlignedVector256(b + i), acc0);
            acc1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 4), Avx.LoadAlignedVector256(b + i + 4), acc1);
            acc2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 8), Avx.LoadAlignedVector256(b + i + 8), acc2);
            acc3 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 12), Avx.LoadAlignedVector256(b + i + 12), acc3);
        }

        // Collapse 4 registers down to 1
        Vector256<double> finalVector = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

        // Remainder Vectorization: Handle the remaining 12 elements (300 - 288)
        // 12 elements fit perfectly into exactly 3 more Vector256<double> registers. No scalar loop required.
        Vector256<double> r0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 288), Avx.LoadAlignedVector256(b + 288), finalVector);
        Vector256<double> r1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 292), Avx.LoadAlignedVector256(b + 292), Vector256<double>.Zero);
        Vector256<double> r2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 296), Avx.LoadAlignedVector256(b + 296), Vector256<double>.Zero);

        finalVector = Avx.Add(r0, Avx.Add(r1, r2));

        // High-performance horizontal fold for double precision
        // Extract lower and upper 128-bit paths (2 doubles each)
        Vector128<double> low = finalVector.GetLower();
        Vector128<double> high = finalVector.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);

        // Shuffle the 2 remaining double slots and add
        Vector128<double> shuffled = Sse2.Shuffle(sum, sum, 0b01);
        sum = Sse2.Add(sum, shuffled);

        return sum.ToScalar();
    }
}

public unsafe static class VectorEngineFloat
{
    const int VectorSize256 = 8; // 8 floats per Vector256
    const int UnrollFactor = 8;  // 8x unrolling to saturate execution ports

    /// <summary>
    /// Apex CPU Dot Product implementation.
    /// Prerequisites: Input pointers MUST be 64-byte aligned via NativeMemory.AlignedAlloc 
    /// to guarantee zero cache-line splits and enable VMOVAPS.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe float ComputeDotProduct300(float* a, float* b, int length)
    {
        // Technique 1: FMA3 + 8-Way ILP Interleaving to hide FMA latency cycles
        int step = VectorSize256 * UnrollFactor; // 64 floats processed per loop
        int iterations = length & ~(step - 1);  // Fast mask for multiples of 64

        Vector256<float> acc0 = Vector256<float>.Zero;
        Vector256<float> acc1 = Vector256<float>.Zero;
        Vector256<float> acc2 = Vector256<float>.Zero;
        Vector256<float> acc3 = Vector256<float>.Zero;
        Vector256<float> acc4 = Vector256<float>.Zero;
        Vector256<float> acc5 = Vector256<float>.Zero;
        Vector256<float> acc6 = Vector256<float>.Zero;
        Vector256<float> acc7 = Vector256<float>.Zero;

        int i = 0;
        for (; i < iterations; i += step)
        {
            // Technique 2: Software Prefetching via T0 hint (L1 cache allocation)
            // Lookahead distance calibrated for sequential high-dimensional embedding spaces
            Avx.Prefetch0(a + i + 128);
            Avx.Prefetch0(b + i + 128);

            // Technique 3: Direct Hardware Intrinsics bypassing managed overhead
            // Merges multiplication and addition into a single CPU cycle per register
            acc0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i), Avx.LoadAlignedVector256(b + i), acc0);
            acc1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 8), Avx.LoadAlignedVector256(b + i + 8), acc1);
            acc2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 16), Avx.LoadAlignedVector256(b + i + 16), acc2);
            acc3 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 24), Avx.LoadAlignedVector256(b + i + 24), acc3);
            acc4 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 32), Avx.LoadAlignedVector256(b + i + 32), acc4);
            acc5 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 40), Avx.LoadAlignedVector256(b + i + 40), acc5);
            acc6 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 48), Avx.LoadAlignedVector256(b + i + 48), acc6);
            acc7 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 56), Avx.LoadAlignedVector256(b + i + 56), acc7);
        }

        // Tree-reduction of accumulation registers to prevent internal stalls
        Vector256<float> sum0 = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
        Vector256<float> sum1 = Avx.Add(Avx.Add(acc4, acc5), Avx.Add(acc6, acc7));
        Vector256<float> finalVector = Avx.Add(sum0, sum1);

        // Fast horizontal fold using SSE shuffles
        Vector128<float> low = finalVector.GetLower();
        Vector128<float> high = finalVector.GetUpper();
        Vector128<float> folded = Sse.Add(low, high);
        folded = Sse.Add(folded, Sse.Shuffle(folded, folded, 0b01_00_11_10));
        folded = Sse.Add(folded, Sse.Shuffle(folded, folded, 0b10_11_00_01));

        float result = folded.ToScalar();

        // Remainder loop handles dimensions not perfectly divisible by 64
        for (; i < length; i++)
        {
            result += a[i] * b[i];
        }

        return result;
    }
}

public static class LatentDim
{
    public const int Dolma = 300;
}

public unsafe readonly record struct LatentVector : IDisposable
{
    private const int Dimensions = 300;
    private const int AlignmentBytes = 64; // Ensures VMOVAPS/VMOVAPS compatibility
    private const int MemorySize = Dimensions * sizeof(double); // Exactly 2400 bytes

    private readonly UIntPtr _embeddings;

    // Fast bare-metal accessors
    public double* Ptr => (double*)_embeddings.ToPointer();
    public int Dim => Dimensions;
    public int Count => Dimensions;

    public static readonly LatentVector Zero = new LatentVector(0.0);
    public bool IsZero => Dimensions == 0 ||
        this.Length() < double.MinValue;

    public static readonly LatentVector One = new LatentVector(1.0);

    public static readonly LatentVector PI = new LatentVector(Math.PI);

    public static readonly LatentVector PIo2 = new LatentVector(Math.PI / 2.0);

    public static readonly LatentVector PIo4 = new LatentVector(Math.PI / 4.0);

    public static readonly LatentVector TwoPI = new LatentVector(2.0 * Math.PI);

    public static readonly LatentVector FourPI = new LatentVector(4.0 * Math.PI);

    static readonly Random rand = new Random();

    public static LatentVector RandomUnit() => new LatentVector(
        Enumerable.Range(0, 300).Select(x => rand.NextDouble() * 2.0 - 1.0).ToArray());

    public LatentVector(double scalar)
    {
        _embeddings = (UIntPtr)NativeMemory.AlignedAlloc(MemorySize, AlignmentBytes);

        var arr = new double[Dimensions];
        for (int i = 0; i < Dimensions; i++)
        {
            arr[i] = scalar;
        }
        
        fixed (double* pSrc = arr)
        {
            NativeMemory.Copy(pSrc, Ptr, MemorySize);
        }
    }
    /// <summary>
    /// Allocates an explicitly 64-byte aligned block of unmanaged memory initialized to zero.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVector()
    {
        // AlignedAlloc does not guarantee zeroed memory; manually zero via register broadcast
        _embeddings = (UIntPtr)NativeMemory.AlignedAlloc(MemorySize, AlignmentBytes);
        Clear();
    }

    /// <summary>
    /// Instantiates wrapper around an existing unmanaged pointer without copying.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVector(double* ptr)
    {
        _embeddings = (UIntPtr)ptr;
    }

    /// <summary>
    /// Direct blit constructor from a managed array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVector(double[] source) : this()
    {
        if (source.Length != 300)
            throw new ArgumentException("Embedding array must be exactly 300 dimensions.");

        if (source.Length < Dimensions) throw new ArgumentException($"Source array must have at least {Dimensions} elements.");
        fixed (double* pSrc = source)
        {
            NativeMemory.Copy(pSrc, Ptr, MemorySize);
        }
    }



    // Explicit Operators for raw address arithmetic
    public static implicit operator LatentVector(double* ptr) => new(ptr);
    public static implicit operator double*(LatentVector vector) => vector.Ptr;

    #region Factory Primitives

    /// <summary>
    /// Generates a vector populated entirely with 1.0.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVector CreateOnes()
    {
        var vec = new LatentVector();
        vec.AddInPlace(1.0);
        return vec;
    }

    /// <summary>
    /// Generates a vector populated with a uniform random distribution using a fast xorshift derivation.
    /// </summary>
    public static LatentVector CreateRandom(int seed)
    {
        var vec = new LatentVector();
        double* dest = vec.Ptr;

        // Pseudo-RNG loop (Non-vectorized due to state transformation, executed once at initialization)
        ulong x = (ulong)seed;
        for (int i = 0; i < Dimensions; i++)
        {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            dest[i] = (double)(x % 1000000) / 1000000.0;
        }
        return vec;
    }

    #endregion

    #region In-Place Vector Mathematics

    /// <summary>
    /// Zeroes out the entire internal memory buffer.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public void Clear()
    {
        double* dest = Ptr;
        Vector256<double> zero = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.StoreAligned(dest + i, zero);
            Avx.StoreAligned(dest + i + 4, zero);
            Avx.StoreAligned(dest + i + 8, zero);
            Avx.StoreAligned(dest + i + 12, zero);
        }
        Avx.StoreAligned(dest + 288, zero);
        Avx.StoreAligned(dest + 292, zero);
        Avx.StoreAligned(dest + 296, zero);
    }

    /// <summary>
    /// Vectorized In-Place Element Addition (FMA3 / AVX2)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector AddInPlace(double value)
    {
        double* dest = Ptr;
        Vector256<double> valVec = Vector256.Create(value);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.StoreAligned(dest + i, Avx.Add(Avx.LoadAlignedVector256(dest + i), valVec));
            Avx.StoreAligned(dest + i + 4, Avx.Add(Avx.LoadAlignedVector256(dest + i + 4), valVec));
            Avx.StoreAligned(dest + i + 8, Avx.Add(Avx.LoadAlignedVector256(dest + i + 8), valVec));
            Avx.StoreAligned(dest + i + 12, Avx.Add(Avx.LoadAlignedVector256(dest + i + 12), valVec));
        }
        Avx.StoreAligned(dest + 288, Avx.Add(Avx.LoadAlignedVector256(dest + 288), valVec));
        Avx.StoreAligned(dest + 292, Avx.Add(Avx.LoadAlignedVector256(dest + 292), valVec));
        Avx.StoreAligned(dest + 296, Avx.Add(Avx.LoadAlignedVector256(dest + 296), valVec));
        return this;
    }

    /// <summary>
    /// Vectorized In-Place Accumulation with another LatentVector.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector AddInPlace(LatentVector other)
    {
        double* dest = Ptr;
        double* src = other.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.Prefetch0(src + i + 32);
            Avx.StoreAligned(dest + i, Avx.Add(Avx.LoadAlignedVector256(dest + i), Avx.LoadAlignedVector256(src + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Add(Avx.LoadAlignedVector256(dest + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Add(Avx.LoadAlignedVector256(dest + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Add(Avx.LoadAlignedVector256(dest + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Add(Avx.LoadAlignedVector256(dest + 288), Avx.LoadAlignedVector256(src + 288)));
        Avx.StoreAligned(dest + 292, Avx.Add(Avx.LoadAlignedVector256(dest + 292), Avx.LoadAlignedVector256(src + 292)));
        Avx.StoreAligned(dest + 296, Avx.Add(Avx.LoadAlignedVector256(dest + 296), Avx.LoadAlignedVector256(src + 296)));

        return this;
    }

    /// <summary>
    /// Vectorized In-Place Subtraction of another LatentVector.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector SubtractInPlace(LatentVector other)
    {
        double* dest = Ptr;
        double* src = other.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.Prefetch0(src + i + 32);
            Avx.StoreAligned(dest + i, Avx.Subtract(Avx.LoadAlignedVector256(dest + i), Avx.LoadAlignedVector256(src + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(dest + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(dest + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(dest + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Subtract(Avx.LoadAlignedVector256(dest + 288), Avx.LoadAlignedVector256(src + 288)));
        Avx.StoreAligned(dest + 292, Avx.Subtract(Avx.LoadAlignedVector256(dest + 292), Avx.LoadAlignedVector256(src + 292)));
        Avx.StoreAligned(dest + 296, Avx.Subtract(Avx.LoadAlignedVector256(dest + 296), Avx.LoadAlignedVector256(src + 296)));
        return this;
    }

    /// <summary>
    /// Vectorized In-Place Hadamard Division using raw pointer source.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public void DivideInPlace(double* src)
    {
        double* dest = Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.Prefetch0(src + i + 32);

            Avx.StoreAligned(dest + i,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i),
                    Avx.LoadAlignedVector256(src + i)));

            Avx.StoreAligned(dest + i + 4,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 4),
                    Avx.LoadAlignedVector256(src + i + 4)));

            Avx.StoreAligned(dest + i + 8,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 8),
                    Avx.LoadAlignedVector256(src + i + 8)));

            Avx.StoreAligned(dest + i + 12,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 12),
                    Avx.LoadAlignedVector256(src + i + 12)));
        }

        // Tail blocks
        Avx.StoreAligned(dest + 288,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 288),
                Avx.LoadAlignedVector256(src + 288)));

        Avx.StoreAligned(dest + 292,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 292),
                Avx.LoadAlignedVector256(src + 292)));

        Avx.StoreAligned(dest + 296,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 296),
                Avx.LoadAlignedVector256(src + 296)));
    }

    /// <summary>
    /// Vectorized In-Place Scalar Multiplication.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector MultiplyInPlace(double scalar)
    {
        double* dest = Ptr;

        // Broadcast scalar into a 256-bit AVX register
        var vScalar = Vector256.Create(scalar);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);

            Avx.StoreAligned(dest + i,
                Avx.Multiply(
                    Avx.LoadAlignedVector256(dest + i),
                    vScalar));

            Avx.StoreAligned(dest + i + 4,
                Avx.Multiply(
                    Avx.LoadAlignedVector256(dest + i + 4),
                    vScalar));

            Avx.StoreAligned(dest + i + 8,
                Avx.Multiply(
                    Avx.LoadAlignedVector256(dest + i + 8),
                    vScalar));

            Avx.StoreAligned(dest + i + 12,
                Avx.Multiply(
                    Avx.LoadAlignedVector256(dest + i + 12),
                    vScalar));
        }

        // Tail blocks (same pattern as your multiply/divide kernels)
        Avx.StoreAligned(dest + 288,
            Avx.Multiply(
                Avx.LoadAlignedVector256(dest + 288),
                vScalar));

        Avx.StoreAligned(dest + 292,
            Avx.Multiply(
                Avx.LoadAlignedVector256(dest + 292),
                vScalar));

        Avx.StoreAligned(dest + 296,
            Avx.Multiply(
                Avx.LoadAlignedVector256(dest + 296),
                vScalar));

        return this;
    }

    /// <summary>
    /// Vectorized In-Place Scalar Division.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector DivideInPlace(double scalar)
    {
        double* dest = Ptr;

        var vScalar = Vector256.Create(scalar);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);

            Avx.StoreAligned(dest + i,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i),
                    vScalar));

            Avx.StoreAligned(dest + i + 4,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 4),
                    vScalar));

            Avx.StoreAligned(dest + i + 8,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 8),
                    vScalar));

            Avx.StoreAligned(dest + i + 12,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 12),
                    vScalar));
        }

        // Tail blocks
        Avx.StoreAligned(dest + 288,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 288),
                vScalar));

        Avx.StoreAligned(dest + 292,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 292),
                vScalar));

        Avx.StoreAligned(dest + 296,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 296),
                vScalar));

        return this;
    }

    /// <summary>
    /// Vectorized In-Place Hadamard (Element-wise) Division.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector DivideInPlace(LatentVector other)
    {
        double* dest = Ptr;
        double* src = other.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.Prefetch0(src + i + 32);

            Avx.StoreAligned(dest + i,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i),
                    Avx.LoadAlignedVector256(src + i)));

            Avx.StoreAligned(dest + i + 4,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 4),
                    Avx.LoadAlignedVector256(src + i + 4)));

            Avx.StoreAligned(dest + i + 8,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 8),
                    Avx.LoadAlignedVector256(src + i + 8)));

            Avx.StoreAligned(dest + i + 12,
                Avx.Divide(
                    Avx.LoadAlignedVector256(dest + i + 12),
                    Avx.LoadAlignedVector256(src + i + 12)));
        }

        // Tail blocks (same as your multiply kernel)
        Avx.StoreAligned(dest + 288,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 288),
                Avx.LoadAlignedVector256(src + 288)));

        Avx.StoreAligned(dest + 292,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 292),
                Avx.LoadAlignedVector256(src + 292)));

        Avx.StoreAligned(dest + 296,
            Avx.Divide(
                Avx.LoadAlignedVector256(dest + 296),
                Avx.LoadAlignedVector256(src + 296)));
        return this;
    }

    /// <summary>
    /// Vectorized In-Place Hadamard (Element-wise) Multiplication.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector MultiplyInPlace(LatentVector other)
    {
        double* dest = Ptr;
        double* src = other.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.Prefetch0(src + i + 32);
            Avx.StoreAligned(dest + i, Avx.Multiply(Avx.LoadAlignedVector256(dest + i), Avx.LoadAlignedVector256(src + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Multiply(Avx.LoadAlignedVector256(dest + 288), Avx.LoadAlignedVector256(src + 288)));
        Avx.StoreAligned(dest + 292, Avx.Multiply(Avx.LoadAlignedVector256(dest + 292), Avx.LoadAlignedVector256(src + 292)));
        Avx.StoreAligned(dest + 296, Avx.Multiply(Avx.LoadAlignedVector256(dest + 296), Avx.LoadAlignedVector256(src + 296)));
        return this;
    }

    #endregion

    #region Metric Operations

    /// <summary>
    /// High-Performance Dot Product with another 300-dimension vector.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public double Dot(LatentVector other)
    {
        double* a = Ptr;
        double* b = other.Ptr;

        Vector256<double> acc0 = Vector256<double>.Zero;
        Vector256<double> acc1 = Vector256<double>.Zero;
        Vector256<double> acc2 = Vector256<double>.Zero;
        Vector256<double> acc3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(a + i + 32);
            Avx.Prefetch0(b + i + 32);

            acc0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i), Avx.LoadAlignedVector256(b + i), acc0);
            acc1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 4), Avx.LoadAlignedVector256(b + i + 4), acc1);
            acc2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 8), Avx.LoadAlignedVector256(b + i + 8), acc2);
            acc3 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + i + 12), Avx.LoadAlignedVector256(b + i + 12), acc3);
        }

        Vector256<double> finalVector = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));

        // Remainder Vectorization (12 items)
        Vector256<double> r0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 288), Avx.LoadAlignedVector256(b + 288), finalVector);
        Vector256<double> r1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 292), Avx.LoadAlignedVector256(b + 292), Vector256<double>.Zero);
        Vector256<double> r2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(a + 296), Avx.LoadAlignedVector256(b + 296), Vector256<double>.Zero);

        finalVector = Avx.Add(r0, Avx.Add(r1, r2));

        Vector128<double> low = finalVector.GetLower();
        Vector128<double> high = finalVector.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        sum = Sse2.Add(sum, Sse2.Shuffle(sum, sum, 0b01));

        return sum.ToScalar();
    }

    public double Length()
    {
        return Math.Sqrt(Dot(this));
    }


    /// <summary>
    /// Self-Normalization utilizing a single-pass reciprocal square root operation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public LatentVector NormalizeInPlace()
    {
        double magnitudeSquared = Dot(this);
        if (magnitudeSquared <= 1e-15) return this;

        double invNorm = 1.0 / Math.Sqrt(magnitudeSquared);
        Vector256<double> invNormVec = Vector256.Create(invNorm);
        double* dest = Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(dest + i + 32);
            Avx.StoreAligned(dest + i, Avx.Multiply(Avx.LoadAlignedVector256(dest + i), invNormVec));
            Avx.StoreAligned(dest + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 4), invNormVec));
            Avx.StoreAligned(dest + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 8), invNormVec));
            Avx.StoreAligned(dest + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(dest + i + 12), invNormVec));
        }

        Avx.StoreAligned(dest + 288, Avx.Multiply(Avx.LoadAlignedVector256(dest + 288), invNormVec));
        Avx.StoreAligned(dest + 292, Avx.Multiply(Avx.LoadAlignedVector256(dest + 292), invNormVec));
        Avx.StoreAligned(dest + 296, Avx.Multiply(Avx.LoadAlignedVector256(dest + 296), invNormVec));
        return this;
    }

    #endregion

    #region Lifecycle & Utility Primitives

    /// <summary>
    /// Deep-clones the current memory block into an independent, aligned LatentVector context.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVector Copy()
    {
        var clone = new LatentVector();
        NativeMemory.Copy(Ptr, clone.Ptr, MemorySize);
        return clone;
    }

    /// <summary>
    /// Safe indexer extraction. Incurs branch overhead; prioritize direct Ptr manipulation in hot paths.
    /// </summary>
    public double this[int index]
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            if ((uint)index >= Dimensions) throw new IndexOutOfRangeException();
            return Ptr[index];
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        set
        {
            if ((uint)index >= Dimensions) throw new IndexOutOfRangeException();
            Ptr[index] = value;
        }
    }

    /// <summary>
    /// Explicitly frees the unmanaged 64-byte aligned block.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Dispose()
    {
        if (_embeddings != UIntPtr.Zero)
        {
            NativeMemory.AlignedFree((void*)_embeddings.ToPointer());
        }
    }

    #endregion


    #region Scalar Operators

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVector Scale(LatentVector a, double s)
    {
        var r = new LatentVector();
        double* src = a.Ptr;
        double* dest = r.Ptr;
        Vector256<double> scalarVec = Vector256.Create(s);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            Avx.StoreAligned(dest + i, Avx.Multiply(Avx.LoadAlignedVector256(src + i), scalarVec));
            Avx.StoreAligned(dest + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 4), scalarVec));
            Avx.StoreAligned(dest + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 8), scalarVec));
            Avx.StoreAligned(dest + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 12), scalarVec));
        }
        Avx.StoreAligned(dest + 288, Avx.Multiply(Avx.LoadAlignedVector256(src + 288), scalarVec));
        Avx.StoreAligned(dest + 292, Avx.Multiply(Avx.LoadAlignedVector256(src + 292), scalarVec));
        Avx.StoreAligned(dest + 296, Avx.Multiply(Avx.LoadAlignedVector256(src + 296), scalarVec));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double Cosine(LatentVector a, LatentVector b)
    {
        double magA = a.Dot(a);
        double magB = b.Dot(b);

        if (magA <= 1e-15 || magB <= 1e-15) return 0.0;

        return a.Dot(b) * (1.0 / Math.Sqrt(magA * magB));
    }

    #endregion

    #region Vector-to-Vector Algebra

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVector VectorAdd(LatentVector a, LatentVector b)
    {
        var r = new LatentVector();
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            Avx.StoreAligned(dest + i, Avx.Add(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Add(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288)));
        Avx.StoreAligned(dest + 292, Avx.Add(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292)));
        Avx.StoreAligned(dest + 296, Avx.Add(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296)));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVector VectorSub(LatentVector a, LatentVector b)
    {
        var r = new LatentVector();
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            Avx.StoreAligned(dest + i, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288)));
        Avx.StoreAligned(dest + 292, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292)));
        Avx.StoreAligned(dest + 296, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296)));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVector VectorDistance(LatentVector a, LatentVector b) => VectorSub(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVector VectorDot(LatentVector a, LatentVector b) => VectorScale(a, b);

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVector VectorScale(LatentVector a, LatentVector b)
    {
        var r = new LatentVector();
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            Avx.StoreAligned(dest + i, Avx.Multiply(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Multiply(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288)));
        Avx.StoreAligned(dest + 292, Avx.Multiply(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292)));
        Avx.StoreAligned(dest + 296, Avx.Multiply(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296)));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVector AnalogyVector(LatentVector a, LatentVector b, LatentVector c)
    {
        var r = new LatentVector();
        double* pA = a.Ptr;
        double* pB = b.Ptr;
        double* pC = c.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(pA + i + 32);
            Avx.Prefetch0(pB + i + 32);
            Avx.Prefetch0(pC + i + 32);

            Avx.StoreAligned(dest + i, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + i), Avx.LoadAlignedVector256(pA + i)), Avx.LoadAlignedVector256(pC + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + i + 4), Avx.LoadAlignedVector256(pA + i + 4)), Avx.LoadAlignedVector256(pC + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + i + 8), Avx.LoadAlignedVector256(pA + i + 8)), Avx.LoadAlignedVector256(pC + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + i + 12), Avx.LoadAlignedVector256(pA + i + 12)), Avx.LoadAlignedVector256(pC + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + 288), Avx.LoadAlignedVector256(pA + 288)), Avx.LoadAlignedVector256(pC + 288)));
        Avx.StoreAligned(dest + 292, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + 292), Avx.LoadAlignedVector256(pA + 292)), Avx.LoadAlignedVector256(pC + 292)));
        Avx.StoreAligned(dest + 296, Avx.Add(Avx.Subtract(Avx.LoadAlignedVector256(pB + 296), Avx.LoadAlignedVector256(pA + 296)), Avx.LoadAlignedVector256(pC + 296)));

        return r;
    }

    #endregion

    #region Collection Aggregations

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static LatentVector VectorAverage(IEnumerable<LatentVector> vectors)
    {
        if (vectors is List<LatentVector> list) return VectorAverageSpan(CollectionsMarshal.AsSpan(list));

        using var enumerator = vectors.GetEnumerator();
        if (!enumerator.MoveNext()) return new LatentVector();

        var sum = new LatentVector();
        double* sumPtr = sum.Ptr;
        int count = 1;

        NativeMemory.Copy(enumerator.Current.Ptr, sumPtr, MemorySize);

        while (enumerator.MoveNext())
        {
            double* src = enumerator.Current.Ptr;
            count++;

            int i = 0;
            for (; i < 288; i += 16)
            {
                Avx.StoreAligned(sumPtr + i, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i), Avx.LoadAlignedVector256(src + i)));
                Avx.StoreAligned(sumPtr + i + 4, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
                Avx.StoreAligned(sumPtr + i + 8, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
                Avx.StoreAligned(sumPtr + i + 12, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
            }
            Avx.StoreAligned(sumPtr + 288, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 288), Avx.LoadAlignedVector256(src + 288)));
            Avx.StoreAligned(sumPtr + 292, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 292), Avx.LoadAlignedVector256(src + 292)));
            Avx.StoreAligned(sumPtr + 296, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 296), Avx.LoadAlignedVector256(src + 296)));
        }

        double invCount = 1.0 / count;
        sum.AddInPlace(invCount);
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVector Average(IEnumerable<LatentVector> vectors) => VectorAverage(vectors);

    private static LatentVector VectorAverageSpan(ReadOnlySpan<LatentVector> span)
    {
        if (span.IsEmpty) return new LatentVector();

        var sum = new LatentVector();
        double* sumPtr = sum.Ptr;
        NativeMemory.Copy(span[0].Ptr, sumPtr, MemorySize);

        for (int s = 1; s < span.Length; s++)
        {
            double* src = span[s].Ptr;
            int i = 0;
            for (; i < 288; i += 16)
            {
                Avx.StoreAligned(sumPtr + i, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i), Avx.LoadAlignedVector256(src + i)));
                Avx.StoreAligned(sumPtr + i + 4, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
                Avx.StoreAligned(sumPtr + i + 8, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
                Avx.StoreAligned(sumPtr + i + 12, Avx.Add(Avx.LoadAlignedVector256(sumPtr + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
            }
            Avx.StoreAligned(sumPtr + 288, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 288), Avx.LoadAlignedVector256(src + 288)));
            Avx.StoreAligned(sumPtr + 292, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 292), Avx.LoadAlignedVector256(src + 292)));
            Avx.StoreAligned(sumPtr + 296, Avx.Add(Avx.LoadAlignedVector256(sumPtr + 296), Avx.LoadAlignedVector256(src + 296)));
        }

        sum.AddInPlace(1.0 / span.Length);
        return sum;
    }

    #endregion

    #region Internal Vector Horizontal Reductions

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double Sum(LatentVector vector)
    {
        double* src = vector.Ptr;
        Vector256<double> acc0 = Vector256<double>.Zero;
        Vector256<double> acc1 = Vector256<double>.Zero;
        Vector256<double> acc2 = Vector256<double>.Zero;
        Vector256<double> acc3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            acc0 = Avx.Add(acc0, Avx.LoadAlignedVector256(src + i));
            acc1 = Avx.Add(acc1, Avx.LoadAlignedVector256(src + i + 4));
            acc2 = Avx.Add(acc2, Avx.LoadAlignedVector256(src + i + 8));
            acc3 = Avx.Add(acc3, Avx.LoadAlignedVector256(src + i + 12));
        }

        Vector256<double> final = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
        final = Avx.Add(final, Avx.LoadAlignedVector256(src + 288));
        final = Avx.Add(final, Avx.LoadAlignedVector256(src + 292));
        final = Avx.Add(final, Avx.LoadAlignedVector256(src + 296));

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        return sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double Average(LatentVector vector) => Sum(vector) * (1.0 / Dimensions);

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double Max(LatentVector vector)
    {
        double* src = vector.Ptr;
        Vector256<double> maxVec = Avx.LoadAlignedVector256(src);

        int i = 4;
        for (; i < 288; i += 16)
        {
            maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + i));
            maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + i + 4));
            maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + i + 8));
            maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + i + 12));
        }
        maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + 288));
        maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + 292));
        maxVec = Avx.Max(maxVec, Avx.LoadAlignedVector256(src + 296));

        Vector128<double> low = maxVec.GetLower();
        Vector128<double> high = maxVec.GetUpper();
        Vector128<double> final = Sse2.Max(low, high);
        return Math.Max(final.ToScalar(), Sse2.Shuffle(final, final, 0b01).ToScalar());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double Min(LatentVector vector)
    {
        double* src = vector.Ptr;
        Vector256<double> minVec = Avx.LoadAlignedVector256(src);

        int i = 4;
        for (; i < 288; i += 16)
        {
            minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + i));
            minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + i + 4));
            minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + i + 8));
            minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + i + 12));
        }
        minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + 288));
        minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + 292));
        minVec = Avx.Min(minVec, Avx.LoadAlignedVector256(src + 296));

        Vector128<double> low = minVec.GetLower();
        Vector128<double> high = minVec.GetUpper();
        Vector128<double> final = Sse2.Min(low, high);
        return Math.Min(final.ToScalar(), Sse2.Shuffle(final, final, 0b01).ToScalar());
    }

    #endregion

    #region Central Tendency & Statistical Distribution

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double Median(LatentVector vectors)
    {
        // Allocation-free median using stack memory for 300 elements (2400 bytes)
        double* buffer = stackalloc double[Dimensions];
        NativeMemory.Copy(vectors.Ptr, buffer, MemorySize);

        // Introselect or hyper-optimized sorting span
        var span = new Span<double>(buffer, Dimensions);
        span.Sort();

        // Constants resolved at compile-time: mid = 150
        return (span[149] + span[150]) * 0.5;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double GeometricMean(LatentVector vectors)
    {
        double* src = vectors.Ptr;
        Vector256<double> prod0 = Vector256.Create(1.0);
        Vector256<double> prod1 = Vector256.Create(1.0);
        Vector256<double> prod2 = Vector256.Create(1.0);
        Vector256<double> prod3 = Vector256.Create(1.0);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            prod0 = Avx.Multiply(prod0, Avx.LoadAlignedVector256(src + i));
            prod1 = Avx.Multiply(prod1, Avx.LoadAlignedVector256(src + i + 4));
            prod2 = Avx.Multiply(prod2, Avx.LoadAlignedVector256(src + i + 8));
            prod3 = Avx.Multiply(prod3, Avx.LoadAlignedVector256(src + i + 12));
        }
        Vector256<double> final = Avx.Multiply(Avx.Multiply(prod0, prod1), Avx.Multiply(prod2, prod3));
        final = Avx.Multiply(final, Avx.LoadAlignedVector256(src + 288));
        final = Avx.Multiply(final, Avx.LoadAlignedVector256(src + 292));
        final = Avx.Multiply(final, Avx.LoadAlignedVector256(src + 296));

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> combined = Sse2.Multiply(low, high);
        double totalProduct = combined.ToScalar() * Sse2.Shuffle(combined, combined, 0b01).ToScalar();

        return Math.Pow(totalProduct, 1.0 / Dimensions);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double HarmonicMean(LatentVector vectors)
    {
        double* src = vectors.Ptr;
        Vector256<double> sumVec0 = Vector256<double>.Zero;
        Vector256<double> sumVec1 = Vector256<double>.Zero;
        Vector256<double> sumVec2 = Vector256<double>.Zero;
        Vector256<double> sumVec3 = Vector256<double>.Zero;
        Vector256<double> ones = Vector256.Create(1.0);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            sumVec0 = Avx.Add(sumVec0, Avx.Divide(ones, Avx.LoadAlignedVector256(src + i)));
            sumVec1 = Avx.Add(sumVec1, Avx.Divide(ones, Avx.LoadAlignedVector256(src + i + 4)));
            sumVec2 = Avx.Add(sumVec2, Avx.Divide(ones, Avx.LoadAlignedVector256(src + i + 8)));
            sumVec3 = Avx.Add(sumVec3, Avx.Divide(ones, Avx.LoadAlignedVector256(src + i + 12)));
        }
        Vector256<double> final = Avx.Add(Avx.Add(sumVec0, sumVec1), Avx.Add(sumVec2, sumVec3));
        final = Avx.Add(final, Avx.Divide(ones, Avx.LoadAlignedVector256(src + 288)));
        final = Avx.Add(final, Avx.Divide(ones, Avx.LoadAlignedVector256(src + 292)));
        final = Avx.Add(final, Avx.Divide(ones, Avx.LoadAlignedVector256(src + 296)));

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        double totalReciprocalSum = sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();

        return Dimensions / totalReciprocalSum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double Variance(LatentVector x)
    {
        double mean = Average(x);
        double* src = x.Ptr;
        Vector256<double> meanVec = Vector256.Create(mean);
        Vector256<double> diff0, diff1, diff2, diff3;
        Vector256<double> sumSq0 = Vector256<double>.Zero;
        Vector256<double> sumSq1 = Vector256<double>.Zero;
        Vector256<double> sumSq2 = Vector256<double>.Zero;
        Vector256<double> sumSq3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            diff0 = Avx.Subtract(Avx.LoadAlignedVector256(src + i), meanVec);
            diff1 = Avx.Subtract(Avx.LoadAlignedVector256(src + i + 4), meanVec);
            diff2 = Avx.Subtract(Avx.LoadAlignedVector256(src + i + 8), meanVec);
            diff3 = Avx.Subtract(Avx.LoadAlignedVector256(src + i + 12), meanVec);

            sumSq0 = Fma.MultiplyAdd(diff0, diff0, sumSq0);
            sumSq1 = Fma.MultiplyAdd(diff1, diff1, sumSq1);
            sumSq2 = Fma.MultiplyAdd(diff2, diff2, sumSq2);
            sumSq3 = Fma.MultiplyAdd(diff3, diff3, sumSq3);
        }
        Vector256<double> final = Avx.Add(Avx.Add(sumSq0, sumSq1), Avx.Add(sumSq2, sumSq3));

        diff0 = Avx.Subtract(Avx.LoadAlignedVector256(src + 288), meanVec);
        diff1 = Avx.Subtract(Avx.LoadAlignedVector256(src + 292), meanVec);
        diff2 = Avx.Subtract(Avx.LoadAlignedVector256(src + 296), meanVec);

        final = Fma.MultiplyAdd(diff0, diff0, final);
        final = Fma.MultiplyAdd(diff1, diff1, final);
        final = Fma.MultiplyAdd(diff2, diff2, final);

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        double totalSumSq = sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();

        return totalSumSq * (1.0 / Dimensions);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double StandardDeviation(LatentVector vectors) => Math.Sqrt(Variance(vectors));

    #endregion

    #region Classical Vector Distance Space Metrics

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double EuclideanDistance(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        Vector256<double> diff0, diff1, diff2, diff3;
        Vector256<double> sumSq0 = Vector256<double>.Zero;
        Vector256<double> sumSq1 = Vector256<double>.Zero;
        Vector256<double> sumSq2 = Vector256<double>.Zero;
        Vector256<double> sumSq3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            diff0 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i));
            diff1 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4));
            diff2 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8));
            diff3 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12));

            sumSq0 = Fma.MultiplyAdd(diff0, diff0, sumSq0);
            sumSq1 = Fma.MultiplyAdd(diff1, diff1, sumSq1);
            sumSq2 = Fma.MultiplyAdd(diff2, diff2, sumSq2);
            sumSq3 = Fma.MultiplyAdd(diff3, diff3, sumSq3);
        }
        Vector256<double> final = Avx.Add(Avx.Add(sumSq0, sumSq1), Avx.Add(sumSq2, sumSq3));

        diff0 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288));
        diff1 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292));
        diff2 = Avx.Subtract(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296));

        final = Fma.MultiplyAdd(diff0, diff0, final);
        final = Fma.MultiplyAdd(diff1, diff1, final);
        final = Fma.MultiplyAdd(diff2, diff2, final);

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        return Math.Sqrt(sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double ManhattanDistance(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        Vector256<double> signMask = Vector256.Create(-0.0); // Bitmask to wipe the sign bit
        Vector256<double> sumAbs0 = Vector256<double>.Zero;
        Vector256<double> sumAbs1 = Vector256<double>.Zero;
        Vector256<double> sumAbs2 = Vector256<double>.Zero;
        Vector256<double> sumAbs3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);

            sumAbs0 = Avx.Add(sumAbs0, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i))));
            sumAbs1 = Avx.Add(sumAbs1, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4))));
            sumAbs2 = Avx.Add(sumAbs2, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8))));
            sumAbs3 = Avx.Add(sumAbs3, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12))));
        }
        Vector256<double> final = Avx.Add(Avx.Add(sumAbs0, sumAbs1), Avx.Add(sumAbs2, sumAbs3));

        final = Avx.Add(final, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288))));
        final = Avx.Add(final, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292))));
        final = Avx.Add(final, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296))));

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        return sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double ChebyshevDistance(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        Vector256<double> signMask = Vector256.Create(-0.0);
        Vector256<double> maxVec = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);

            maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i))));
            maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4))));
            maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8))));
            maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12))));
        }
        maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288))));
        maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292))));
        maxVec = Avx.Max(maxVec, Avx.AndNot(signMask, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296))));

        Vector128<double> low = maxVec.GetLower();
        Vector128<double> high = maxVec.GetUpper();
        Vector128<double> final = Sse2.Max(low, high);
        return Math.Max(final.ToScalar(), Sse2.Shuffle(final, final, 0b01).ToScalar());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double MinkowskiDistance(LatentVector a, LatentVector b, double p)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double sumP = 0;

        // Unrolled scalar transformation execution lane (Math.Pow has no clean 256-bit SIMD primitive equivalent)
        for (int i = 0; i < 300; i++)
        {
            sumP += Math.Pow(Math.Abs(srcA[i] - srcB[i]), p);
        }
        return Math.Pow(sumP, 1.0 / p);
    }

    #endregion

    #region Set & Categorical Metrics

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double JaccardSimilarity(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;

        // Custom allocation-free sequence tracking using sorting arrays on stack
        double* sortedA = stackalloc double[Dimensions];
        double* sortedB = stackalloc double[Dimensions];
        NativeMemory.Copy(srcA, sortedA, MemorySize);
        NativeMemory.Copy(srcB, sortedB, MemorySize);

        var spanA = new Span<double>(sortedA, Dimensions);
        var spanB = new Span<double>(sortedB, Dimensions);
        spanA.Sort();
        spanB.Sort();

        // Single-pass linear intersection/union scanning
        int idxA = 0, idxB = 0;
        int intersection = 0, union = 0;

        while (idxA < Dimensions && idxB < Dimensions)
        {
            if (spanA[idxA] == spanB[idxB])
            {
                intersection++;
                union++;
                double val = spanA[idxA];
                while (idxA < Dimensions && spanA[idxA] == val) idxA++;
                while (idxB < Dimensions && spanB[idxB] == val) idxB++;
            }
            else if (spanA[idxA] < spanB[idxB])
            {
                union++;
                double val = spanA[idxA];
                while (idxA < Dimensions && spanA[idxA] == val) idxA++;
            }
            else
            {
                union++;
                double val = spanB[idxB];
                while (idxB < Dimensions && spanB[idxB] == val) idxB++;
            }
        }
        while (idxA < Dimensions) { union++; double val = spanA[idxA]; while (idxA < Dimensions && spanA[idxA] == val) idxA++; }
        while (idxB < Dimensions) { union++; double val = spanB[idxB]; while (idxB < Dimensions && spanB[idxB] == val) idxB++; }

        return union == 0 ? 1.0 : (double)intersection / union;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double HammingDistance(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        int mismatchCount = 0;

        // Unrolled execution path comparing registers via bit masks
        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);

            mismatchCount += Avx.MoveMask(Avx.CompareNotEqual(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i))) != 0 ? 4 : 0;
            mismatchCount += Avx.MoveMask(Avx.CompareNotEqual(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4))) != 0 ? 4 : 0;
            mismatchCount += Avx.MoveMask(Avx.CompareNotEqual(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8))) != 0 ? 4 : 0;
            mismatchCount += Avx.MoveMask(Avx.CompareNotEqual(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12))) != 0 ? 4 : 0;
        }

        for (; i < Dimensions; i++)
        {
            if (srcA[i] != srcB[i]) mismatchCount++;
        }
        return mismatchCount;
    }

    #endregion

    #region Information Theory & Probability Divergences

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double KullbackLeiblerDivergence(LatentVector p, LatentVector q)
    {
        double* srcP = p.Ptr;
        double* srcQ = q.Ptr;
        double kl = 0;

        // Optimized execution lane tracking logarithmic divergence ratios
        for (int i = 0; i < Dimensions; i++)
        {
            if (srcP[i] > 0.0)
            {
                kl += srcP[i] * Math.Log(srcP[i] / (srcQ[i] + double.MinValue));
            }
        }
        return kl;
    }



    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double JensenShannonDivergence(LatentVector p, LatentVector q)
    {
        double* srcP = p.Ptr;
        double* srcQ = q.Ptr;

        var m = new LatentVector();
        double* srcM = m.Ptr;
        Vector256<double> halfVec = Vector256.Create(0.5);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.StoreAligned(srcM + i, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + i), Avx.LoadAlignedVector256(srcQ + i))));
            Avx.StoreAligned(srcM + i + 4, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + i + 4), Avx.LoadAlignedVector256(srcQ + i + 4))));
            Avx.StoreAligned(srcM + i + 8, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + i + 8), Avx.LoadAlignedVector256(srcQ + i + 8))));
            Avx.StoreAligned(srcM + i + 12, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + i + 12), Avx.LoadAlignedVector256(srcQ + i + 12))));
        }
        Avx.StoreAligned(srcM + 288, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + 288), Avx.LoadAlignedVector256(srcQ + 288))));
        Avx.StoreAligned(srcM + 292, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + 292), Avx.LoadAlignedVector256(srcQ + 292))));
        Avx.StoreAligned(srcM + 296, Avx.Multiply(halfVec, Avx.Add(Avx.LoadAlignedVector256(srcP + 296), Avx.LoadAlignedVector256(srcQ + 296))));

        double jsd = (KullbackLeiblerDivergence(p, m) + KullbackLeiblerDivergence(q, m)) * 0.5;
        m.Dispose();
        return jsd;
    }

    #endregion

    #region Correlation Matrix Mechanics

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double PearsonCorrelation(LatentVector x, LatentVector y)
    {
        double meanX = Average(x);
        double meanY = Average(y);

        double* srcX = x.Ptr;
        double* srcY = y.Ptr;

        Vector256<double> mX = Vector256.Create(meanX);
        Vector256<double> mY = Vector256.Create(meanY);

        Vector256<double> dX0, dX1, dY0, dY1;
        Vector256<double> sumXY = Vector256<double>.Zero;
        Vector256<double> sumXX = Vector256<double>.Zero;
        Vector256<double> sumYY = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 8) // Interleave 8 elements (2 registers) for balanced port distribution
        {
            dX0 = Avx.Subtract(Avx.LoadAlignedVector256(srcX + i), mX);
            dY0 = Avx.Subtract(Avx.LoadAlignedVector256(srcY + i), mY);
            dX1 = Avx.Subtract(Avx.LoadAlignedVector256(srcX + i + 4), mX);
            dY1 = Avx.Subtract(Avx.LoadAlignedVector256(srcY + i + 4), mY);

            sumXY = Fma.MultiplyAdd(dX0, dY0, sumXY);
            sumXX = Fma.MultiplyAdd(dX0, dX0, sumXX);
            sumYY = Fma.MultiplyAdd(dY0, dY0, sumYY);

            sumXY = Fma.MultiplyAdd(dX1, dY1, sumXY);
            sumXX = Fma.MultiplyAdd(dX1, dX1, sumXX);
            sumYY = Fma.MultiplyAdd(dY1, dY1, sumYY);
        }

        dX0 = Avx.Subtract(Avx.LoadAlignedVector256(srcX + 288), mX);
        dY0 = Avx.Subtract(Avx.LoadAlignedVector256(srcY + 288), mY);
        dX1 = Avx.Subtract(Avx.LoadAlignedVector256(srcX + 292), mX);
        dY1 = Avx.Subtract(Avx.LoadAlignedVector256(srcY + 292), mY);
        Vector256<double> dX2 = Avx.Subtract(Avx.LoadAlignedVector256(srcX + 296), mX);
        Vector256<double> dY2 = Avx.Subtract(Avx.LoadAlignedVector256(srcY + 296), mY);

        sumXY = Fma.MultiplyAdd(dX0, dY0, sumXY); sumXX = Fma.MultiplyAdd(dX0, dX0, sumXX); sumYY = Fma.MultiplyAdd(dY0, dY0, sumYY);
        sumXY = Fma.MultiplyAdd(dX1, dY1, sumXY); sumXX = Fma.MultiplyAdd(dX1, dX1, sumXX); sumYY = Fma.MultiplyAdd(dY1, dY1, sumYY);
        sumXY = Fma.MultiplyAdd(dX2, dY2, sumXY); sumXX = Fma.MultiplyAdd(dX2, dX2, sumXX); sumYY = Fma.MultiplyAdd(dY2, dY2, sumYY);

        // Reduction folds
        double totalXY = HorizontalAdd(sumXY);
        double totalXX = HorizontalAdd(sumXX);
        double totalYY = HorizontalAdd(sumYY);

        if (totalXX <= 1e-15 || totalYY <= 1e-15) return 0.0;
        return totalXY * (1.0 / Math.Sqrt(totalXX * totalYY));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double SpearmanCorrelation(LatentVector x, LatentVector y)
    {
        double* srcX = x.Ptr;
        double* srcY = y.Ptr;

        // Raw rank computation using inline index vectors over stack memory
        int* rankX = stackalloc int[Dimensions];
        int* rankY = stackalloc int[Dimensions];

        // Populate rank index tracking
        for (int i = 0; i < Dimensions; i++) { rankX[i] = i; rankY[i] = i; }

        var spanX = new Span<int>(rankX, Dimensions);
        var spanY = new Span<int>(rankY, Dimensions);

        // Native custom sort passing unmanaged references via capturing pointer spaces
        spanX.Sort((left, right) => srcX[left].CompareTo(srcX[right]));
        spanY.Sort((left, right) => srcY[left].CompareTo(srcY[right]));

        var vectorXRank = new LatentVector();
        var vectorYRank = new LatentVector();
        double* pRX = vectorXRank.Ptr;
        double* pRY = vectorYRank.Ptr;

        for (int i = 0; i < Dimensions; i++)
        {
            pRX[spanX[i]] = i;
            pRY[spanY[i]] = i;
        }

        double correlation = PearsonCorrelation(vectorXRank, vectorYRank);
        vectorXRank.Dispose();
        vectorYRank.Dispose();
        return correlation;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double KendallTauCorrelation(LatentVector x, LatentVector y)
    {
        double* srcX = x.Ptr;
        double* srcY = y.Ptr;
        int concordant = 0;
        int discordant = 0;

        // Loop unrolling for pairs evaluation lane
        for (int i = 0; i < Dimensions; i++)
        {
            double xi = srcX[i];
            double yi = srcY[i];

            for (int j = i + 1; j < Dimensions; j++)
            {
                double xDiff = xi - srcX[j];
                double yDiff = yi - srcY[j];
                double product = xDiff * yDiff;

                if (product > 0.0) concordant++;
                else if (product < 0.0) discordant++;
            }
        }
        // Total pairs for 300 dimensions = (300 * 299) / 2 = 44850
        return (double)(concordant - discordant) * (1.0 / 44850.0);
    }

    #endregion

    #region Helper Internal Primitives

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double HorizontalAdd(Vector256<double> v)
    {
        Vector128<double> low = v.GetLower();
        Vector128<double> high = v.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        return sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();
    }

    #endregion


    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector Add(LatentVector a, LatentVector b)
    {
        var r = new LatentVector();
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            Avx.StoreAligned(dest + i, Avx.Add(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Add(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Add(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288)));
        Avx.StoreAligned(dest + 292, Avx.Add(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292)));
        Avx.StoreAligned(dest + 296, Avx.Add(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296)));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector Sub(LatentVector a, LatentVector b)
    {
        var r = new LatentVector();
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;
        double* dest = r.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);
            Avx.StoreAligned(dest + i, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i)));
            Avx.StoreAligned(dest + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4)));
            Avx.StoreAligned(dest + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8)));
            Avx.StoreAligned(dest + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12)));
        }
        Avx.StoreAligned(dest + 288, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288)));
        Avx.StoreAligned(dest + 292, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292)));
        Avx.StoreAligned(dest + 296, Avx.Subtract(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296)));

        return r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe double Dot(LatentVector a, LatentVector b)
    {
        double* srcA = a.Ptr;
        double* srcB = b.Ptr;

        Vector256<double> acc0 = Vector256<double>.Zero;
        Vector256<double> acc1 = Vector256<double>.Zero;
        Vector256<double> acc2 = Vector256<double>.Zero;
        Vector256<double> acc3 = Vector256<double>.Zero;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcA + i + 32);
            Avx.Prefetch0(srcB + i + 32);

            acc0 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + i), Avx.LoadAlignedVector256(srcB + i), acc0);
            acc1 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + i + 4), Avx.LoadAlignedVector256(srcB + i + 4), acc1);
            acc2 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + i + 8), Avx.LoadAlignedVector256(srcB + i + 8), acc2);
            acc3 = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + i + 12), Avx.LoadAlignedVector256(srcB + i + 12), acc3);
        }

        Vector256<double> final = Avx.Add(Avx.Add(acc0, acc1), Avx.Add(acc2, acc3));
        final = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + 288), Avx.LoadAlignedVector256(srcB + 288), final);
        final = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + 292), Avx.LoadAlignedVector256(srcB + 292), final);
        final = Fma.MultiplyAdd(Avx.LoadAlignedVector256(srcA + 296), Avx.LoadAlignedVector256(srcB + 296), final);

        Vector128<double> low = final.GetLower();
        Vector128<double> high = final.GetUpper();
        Vector128<double> sum = Sse2.Add(low, high);
        return sum.ToScalar() + Sse2.Shuffle(sum, sum, 0b01).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe double Norm(LatentVector a) => Math.Sqrt(Dot(a, a));

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector Normalize(LatentVector a)
    {
        double n = Norm(a);
        if (n <= 1e-15) return a.Copy();

        var r = new LatentVector();
        double* src = a.Ptr;
        double* dest = r.Ptr;
        Vector256<double> invNormVec = Vector256.Create(1.0 / n);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);
            Avx.StoreAligned(dest + i, Avx.Multiply(Avx.LoadAlignedVector256(src + i), invNormVec));
            Avx.StoreAligned(dest + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 4), invNormVec));
            Avx.StoreAligned(dest + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 8), invNormVec));
            Avx.StoreAligned(dest + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 12), invNormVec));
        }
        Avx.StoreAligned(dest + 288, Avx.Multiply(Avx.LoadAlignedVector256(src + 288), invNormVec));
        Avx.StoreAligned(dest + 292, Avx.Multiply(Avx.LoadAlignedVector256(src + 292), invNormVec));
        Avx.StoreAligned(dest + 296, Avx.Multiply(Avx.LoadAlignedVector256(src + 296), invNormVec));

        return r;
    }


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double SemanticFlow(LatentVector v, LatentVector direction, double eps = 1e-3)
    {
        using var d = direction.Copy().NormalizeInPlace();
        using var stepVec = LatentVector.Scale(d, eps);

        using var vPlus = v.Copy().AddInPlace(stepVec);
        using var vMinus = v.Copy().SubtractInPlace(stepVec);

        double fPlus = LatentVector.Cosine(vPlus, v);
        double fMinus = LatentVector.Cosine(vMinus, v);

        return (fPlus - fMinus) / (2.0 * eps);
    }



    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector SemanticDiffuse(LatentVector v, double alpha = 0.1, int steps = 5)
    {
        var current = v.Copy();
        Vector256<double> aVec = Vector256.Create(alpha);

        for (int t = 0; t < steps; t++)
        {
            using var lap = SemanticLaplacian(current);
            double* pCur = current.Ptr;
            double* pLap = lap.Ptr;

            int i = 0;
            for (; i < 288; i += 16)
            {
                // Heat manifold update distribution: current = current + (lap * alpha)
                Avx.StoreAligned(pCur + i, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + i), aVec, Avx.LoadAlignedVector256(pCur + i)));
                Avx.StoreAligned(pCur + i + 4, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + i + 4), aVec, Avx.LoadAlignedVector256(pCur + i + 4)));
                Avx.StoreAligned(pCur + i + 8, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + i + 8), aVec, Avx.LoadAlignedVector256(pCur + i + 8)));
                Avx.StoreAligned(pCur + i + 12, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + i + 12), aVec, Avx.LoadAlignedVector256(pCur + i + 12)));
            }
            Avx.StoreAligned(pCur + 288, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + 288), aVec, Avx.LoadAlignedVector256(pCur + 288)));
            Avx.StoreAligned(pCur + 292, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + 292), aVec, Avx.LoadAlignedVector256(pCur + 292)));
            Avx.StoreAligned(pCur + 296, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pLap + 296), aVec, Avx.LoadAlignedVector256(pCur + 296)));

            current.NormalizeInPlace();
        }

        return current;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector SemanticLaplacian(LatentVector v, int k = 8)
    {
        // Offloads allocation overhead to static delegate native buffers
        var rawHits = LatentManifoldOperators.NeighborSearchProvider(v.Ptr, k);
        var laplacian = new LatentVector();
        if (rawHits.Count == 0) return laplacian;

        double* pLap = laplacian.Ptr;
        double* pV = v.Ptr;

        for (int h = 0; h < rawHits.Count; h++)
        {
            double* pN = rawHits[h];
            int i = 0;
            for (; i < 288; i += 16)
            {
                // Accumulate difference topology metrics: sum += (n - v)
                Avx.StoreAligned(pLap + i, Avx.Add(Avx.LoadAlignedVector256(pLap + i), Avx.Subtract(Avx.LoadAlignedVector256(pN + i), Avx.LoadAlignedVector256(pV + i))));
                Avx.StoreAligned(pLap + i + 4, Avx.Add(Avx.LoadAlignedVector256(pLap + i + 4), Avx.Subtract(Avx.LoadAlignedVector256(pN + i + 4), Avx.LoadAlignedVector256(pV + i + 4))));
                Avx.StoreAligned(pLap + i + 8, Avx.Add(Avx.LoadAlignedVector256(pLap + i + 8), Avx.Subtract(Avx.LoadAlignedVector256(pN + i + 8), Avx.LoadAlignedVector256(pV + i + 8))));
                Avx.StoreAligned(pLap + i + 12, Avx.Add(Avx.LoadAlignedVector256(pLap + i + 12), Avx.Subtract(Avx.LoadAlignedVector256(pN + i + 12), Avx.LoadAlignedVector256(pV + i + 12))));
            }
            Avx.StoreAligned(pLap + 288, Avx.Add(Avx.LoadAlignedVector256(pLap + 288), Avx.Subtract(Avx.LoadAlignedVector256(pN + 288), Avx.LoadAlignedVector256(pV + 288))));
            Avx.StoreAligned(pLap + 292, Avx.Add(Avx.LoadAlignedVector256(pLap + 292), Avx.Subtract(Avx.LoadAlignedVector256(pN + 292), Avx.LoadAlignedVector256(pV + 292))));
            Avx.StoreAligned(pLap + 296, Avx.Add(Avx.LoadAlignedVector256(pLap + 296), Avx.Subtract(Avx.LoadAlignedVector256(pN + 296), Avx.LoadAlignedVector256(pV + 296))));
        }

        return laplacian;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector SemanticParallelTransport(LatentVector v, LatentVector d)
    {
        double dd = Dot(d, d);
        if (dd <= 1e-15) return v.Copy();

        double coeff = Dot(v, d) / dd;

        var r = new LatentVector();
        double* pV = v.Ptr;
        double* pD = d.Ptr;
        double* dest = r.Ptr;
        Vector256<double> cVec = Vector256.Create(coeff);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(pV + i + 32);
            Avx.Prefetch0(pD + i + 32);

            Vector256<double> product0 = Avx.Multiply(Avx.LoadAlignedVector256(pD + i), cVec);
            Vector256<double> product1 = Avx.Multiply(Avx.LoadAlignedVector256(pD + i + 4), cVec);
            Vector256<double> product2 = Avx.Multiply(Avx.LoadAlignedVector256(pD + i + 8), cVec);
            Vector256<double> product3 = Avx.Multiply(Avx.LoadAlignedVector256(pD + i + 12), cVec);

            Avx.StoreAligned(dest + i, Avx.Subtract(Avx.LoadAlignedVector256(pV + i), product0));
            Avx.StoreAligned(dest + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(pV + i + 4), product1));
            Avx.StoreAligned(dest + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(pV + i + 8), product2));
            Avx.StoreAligned(dest + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(pV + i + 12), product3));
        }

        Vector256<double> rProd0 = Avx.Multiply(Avx.LoadAlignedVector256(pD + 288), cVec);
        Vector256<double> rProd1 = Avx.Multiply(Avx.LoadAlignedVector256(pD + 292), cVec);
        Vector256<double> rProd2 = Avx.Multiply(Avx.LoadAlignedVector256(pD + 296), cVec);

        Avx.StoreAligned(dest + 288, Avx.Subtract(Avx.LoadAlignedVector256(pV + 288), rProd0));
        Avx.StoreAligned(dest + 292, Avx.Subtract(Avx.LoadAlignedVector256(pV + 292), rProd1));
        Avx.StoreAligned(dest + 296, Avx.Subtract(Avx.LoadAlignedVector256(pV + 296), rProd2));

        return r;
    }


    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe double SemanticCurvature(LatentVector center, IEnumerable<LatentVector> neighbors)
    {
        if (neighbors is List<LatentVector> list) return SemanticCurvatureSpan(center, CollectionsMarshal.AsSpan(list));

        // Fallback enumerator loop avoiding Linq count pollution
        using var enumerator = neighbors.GetEnumerator();
        if (!enumerator.MoveNext()) return 0.0;

        var mean = new LatentVector();
        double* pMean = mean.Ptr;
        int count = 1;

        NativeMemory.Copy(enumerator.Current.Ptr, pMean, MemorySize);

        // First pass: Vectorized accumulation of neighboring manifold clusters
        while (enumerator.MoveNext())
        {
            double* src = enumerator.Current.Ptr;
            count++;

            int i = 0;
            for (; i < 288; i += 16)
            {
                Avx.StoreAligned(pMean + i, Avx.Add(Avx.LoadAlignedVector256(pMean + i), Avx.LoadAlignedVector256(src + i)));
                Avx.StoreAligned(pMean + i + 4, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
                Avx.StoreAligned(pMean + i + 8, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
                Avx.StoreAligned(pMean + i + 12, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
            }
            Avx.StoreAligned(pMean + 288, Avx.Add(Avx.LoadAlignedVector256(pMean + 288), Avx.LoadAlignedVector256(src + 288)));
            Avx.StoreAligned(pMean + 292, Avx.Add(Avx.LoadAlignedVector256(pMean + 292), Avx.LoadAlignedVector256(src + 292)));
            Avx.StoreAligned(pMean + 296, Avx.Add(Avx.LoadAlignedVector256(pMean + 296), Avx.LoadAlignedVector256(src + 296)));
        }

        mean.AddInPlace(1.0 / count);

        // Second pass: Calculate distances without iterator instantiation
        double totalCenterDist = 0.0;
        double totalSpread = 0.0;
        enumerator.Reset();

        while (enumerator.MoveNext())
        {
            LatentVector n = enumerator.Current;
            using var diffCenter = Sub(center, n);
            using var diffSpread = Sub(n, mean);

            totalCenterDist += Norm(diffCenter);
            totalSpread += Norm(diffSpread);
        }

        mean.Dispose();
        double invCount = 1.0 / count;
        return (totalCenterDist - totalSpread) * invCount;
    }

    public static unsafe double SemanticCurvatureSpan(LatentVector center, ReadOnlySpan<LatentVector> neighbors)
    {
        if (neighbors.IsEmpty) return 0.0;

        var mean = new LatentVector();
        double* pMean = mean.Ptr;
        NativeMemory.Copy(neighbors[0].Ptr, pMean, MemorySize);

        for (int s = 1; s < neighbors.Length; s++)
        {
            double* src = neighbors[s].Ptr;
            int i = 0;
            for (; i < 288; i += 16)
            {
                Avx.StoreAligned(pMean + i, Avx.Add(Avx.LoadAlignedVector256(pMean + i), Avx.LoadAlignedVector256(src + i)));
                Avx.StoreAligned(pMean + i + 4, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 4), Avx.LoadAlignedVector256(src + i + 4)));
                Avx.StoreAligned(pMean + i + 8, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 8), Avx.LoadAlignedVector256(src + i + 8)));
                Avx.StoreAligned(pMean + i + 12, Avx.Add(Avx.LoadAlignedVector256(pMean + i + 12), Avx.LoadAlignedVector256(src + i + 12)));
            }
            Avx.StoreAligned(pMean + 288, Avx.Add(Avx.LoadAlignedVector256(pMean + 288), Avx.LoadAlignedVector256(src + 288)));
            Avx.StoreAligned(pMean + 292, Avx.Add(Avx.LoadAlignedVector256(pMean + 292), Avx.LoadAlignedVector256(src + 292)));
            Avx.StoreAligned(pMean + 296, Avx.Add(Avx.LoadAlignedVector256(pMean + 296), Avx.LoadAlignedVector256(src + 296)));
        }

        mean.AddInPlace(1.0 / neighbors.Length);

        double totalCenterDist = 0.0;
        double totalSpread = 0.0;

        for (int s = 0; s < neighbors.Length; s++)
        {
            LatentVector n = neighbors[s];
            using var diffCenter = Sub(center, n);
            using var diffSpread = Sub(n, mean);

            totalCenterDist += Norm(diffCenter);
            totalSpread += Norm(diffSpread);
        }

        mean.Dispose();
        return (totalCenterDist - totalSpread) * (1.0 / neighbors.Length);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVectorComplex SemanticPhaseShift(LatentVector vector, double angle)
    {
        var real = vector;
        var imag = new LatentVector(); // Allocates clean 64-byte aligned block

        double* pSrc = real.Ptr;
        double* destR = real.Ptr; // Modify container output directly to prevent array clones
        double* destI = imag.Ptr;

        Vector256<double> cosVec = Vector256.Create(Math.Cos(angle));
        Vector256<double> sinVec = Vector256.Create(Math.Sin(angle));

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(pSrc + i + 32);
            Vector256<double> v0 = Avx.LoadAlignedVector256(pSrc + i);
            Vector256<double> v1 = Avx.LoadAlignedVector256(pSrc + i + 4);
            Vector256<double> v2 = Avx.LoadAlignedVector256(pSrc + i + 8);
            Vector256<double> v3 = Avx.LoadAlignedVector256(pSrc + i + 12);

            Avx.StoreAligned(destR + i, Avx.Multiply(v0, cosVec));
            Avx.StoreAligned(destR + i + 4, Avx.Multiply(v1, cosVec));
            Avx.StoreAligned(destR + i + 8, Avx.Multiply(v2, cosVec));
            Avx.StoreAligned(destR + i + 12, Avx.Multiply(v3, cosVec));

            Avx.StoreAligned(destI + i, Avx.Multiply(v0, sinVec));
            Avx.StoreAligned(destI + i + 4, Avx.Multiply(v1, sinVec));
            Avx.StoreAligned(destI + i + 8, Avx.Multiply(v2, sinVec));
            Avx.StoreAligned(destI + i + 12, Avx.Multiply(v3, sinVec));
        }

        Vector256<double> r0 = Avx.LoadAlignedVector256(pSrc + 288);
        Vector256<double> r1 = Avx.LoadAlignedVector256(pSrc + 292);
        Vector256<double> r2 = Avx.LoadAlignedVector256(pSrc + 296);

        Avx.StoreAligned(destR + 288, Avx.Multiply(r0, cosVec));
        Avx.StoreAligned(destR + 292, Avx.Multiply(r1, cosVec));
        Avx.StoreAligned(destR + 296, Avx.Multiply(r2, cosVec));

        Avx.StoreAligned(destI + 288, Avx.Multiply(r0, sinVec));
        Avx.StoreAligned(destI + 292, Avx.Multiply(r1, sinVec));
        Avx.StoreAligned(destI + 296, Avx.Multiply(r2, sinVec));

        return new LatentVectorComplex(real, imag);
    }


    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static unsafe void ComputeGeodesicStepInternal(VectorBufferPointer pA, VectorBufferPointer pB, double* dest, double t)
    {
        Vector256<double> tVec = Vector256.Create(t);
        Vector256<double> omtVec = Vector256.Create(1.0 - t);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Vector256<double> xProd0 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + i), omtVec);
            Vector256<double> xProd1 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + i + 4), omtVec);
            Vector256<double> xProd2 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + i + 8), omtVec);
            Vector256<double> xProd3 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + i + 12), omtVec);

            Vector256<double> yProd0 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + i), tVec);
            Vector256<double> yProd1 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + i + 4), tVec);
            Vector256<double> yProd2 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + i + 8), tVec);
            Vector256<double> yProd3 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + i + 12), tVec);

            Avx.StoreAligned(dest + i, Avx.Add(xProd0, yProd0));
            Avx.StoreAligned(dest + i + 4, Avx.Add(xProd1, yProd1));
            Avx.StoreAligned(dest + i + 8, Avx.Add(xProd2, yProd2));
            Avx.StoreAligned(dest + i + 12, Avx.Add(xProd3, yProd3));
        }

        Vector256<double> rxProd0 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + 288), omtVec);
        Vector256<double> rxProd1 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + 292), omtVec);
        Vector256<double> rxProd2 = Avx.Multiply(Avx.LoadAlignedVector256(pA.Ptr + 296), omtVec);

        Vector256<double> ryProd0 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + 288), tVec);
        Vector256<double> ryProd1 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + 292), tVec);
        Vector256<double> ryProd2 = Avx.Multiply(Avx.LoadAlignedVector256(pB.Ptr + 296), tVec);

        Avx.StoreAligned(dest + 288, Avx.Add(rxProd0, ryProd0));
        Avx.StoreAligned(dest + 292, Avx.Add(rxProd1, ryProd1));
        Avx.StoreAligned(dest + 296, Avx.Add(rxProd2, ryProd2));
    }
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static unsafe LatentVector SemanticProjection(LatentVector v, IReadOnlyList<LatentVector> basis)
    {
        var proj = new LatentVector(); // Pre-zero initialized
        if (basis.Count == 0)
        {
            NativeMemory.Copy(v.Ptr, proj.Ptr, MemorySize);
            return proj;
        }

        double* pProj = proj.Ptr;

        for (int b = 0; b < basis.Count; b++)
        {
            LatentVector currentBasis = basis[b];
            using var bn = Normalize(currentBasis);
            double coeff = Dot(v, bn);

            double* pBn = bn.Ptr;
            Vector256<double> cVec = Vector256.Create(coeff);

            int i = 0;
            for (; i < 288; i += 16)
            {
                Avx.StoreAligned(pProj + i, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + i), cVec, Avx.LoadAlignedVector256(pProj + i)));
                Avx.StoreAligned(pProj + i + 4, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + i + 4), cVec, Avx.LoadAlignedVector256(pProj + i + 4)));
                Avx.StoreAligned(pProj + i + 8, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + i + 8), cVec, Avx.LoadAlignedVector256(pProj + i + 8)));
                Avx.StoreAligned(pProj + i + 12, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + i + 12), cVec, Avx.LoadAlignedVector256(pProj + i + 12)));
            }
            Avx.StoreAligned(pProj + 288, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + 288), cVec, Avx.LoadAlignedVector256(pProj + 288)));
            Avx.StoreAligned(pProj + 292, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + 292), cVec, Avx.LoadAlignedVector256(pProj + 292)));
            Avx.StoreAligned(pProj + 296, Fma.MultiplyAdd(Avx.LoadAlignedVector256(pBn + 296), cVec, Avx.LoadAlignedVector256(pProj + 296)));
        }

        return proj;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe LatentVector SemanticResidual(LatentVector v, IReadOnlyList<LatentVector> basis)
    {
        using var proj = SemanticProjection(v, basis);
        return Sub(v, proj);
    }

}
