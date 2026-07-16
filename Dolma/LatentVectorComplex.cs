
using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp.Dolma;

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;


internal static class FmaExtensions
{
    // Alternative ultra-compatible implementation for your complex multiplication inner loop
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<double> MultiplyBehaviorNegateReal(
        Vector256<double> vaI,
        Vector256<double> vbI,
        Vector256<double> ac)
    {
        // Bit-mask representing the sign bit for doubles (0x8000000000000000)
        Vector256<double> signBit = Vector256.Create(-0.0);

        // Invert the sign of vaI to create (-vaI) using zero-overhead XOR
        Vector256<double> negatedVaI = Avx.Xor(vaI, signBit);

        // Computes: (-vaI * vbI) + ac  ===  ac - (vaI * vbI)
        // Invokes high-throughput VFMADD231PD directly
        return Fma.MultiplyAdd(negatedVaI, vbI, ac);
    }
}

public unsafe readonly record struct LatentVectorComplex : IDisposable
{
    private const int Dimensions = LatentDim.Dolma;
    private const int MemorySize = Dimensions * sizeof(double);

    public readonly LatentVector Real;
    public readonly LatentVector Imaginary;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVectorComplex()
    {
        Real = new LatentVector();
        Imaginary = new LatentVector();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVectorComplex(LatentVector real, LatentVector imaginary)
    {
        Real = real;
        Imaginary = imaginary;
    }

    #region High-Performance Mathematical Operations

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexAdd(LatentVectorComplex a, LatentVectorComplex b)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* rA = a.Real.Ptr;
        double* rB = b.Real.Ptr;
        double* iA = a.Imaginary.Ptr;
        double* iB = b.Imaginary.Ptr;

        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(rA + i + 32);
            Avx.Prefetch0(rB + i + 32);
            Avx.Prefetch0(iA + i + 32);
            Avx.Prefetch0(iB + i + 32);

            Avx.StoreAligned(destR + i, Avx.Add(Avx.LoadAlignedVector256(rA + i), Avx.LoadAlignedVector256(rB + i)));
            Avx.StoreAligned(destR + i + 4, Avx.Add(Avx.LoadAlignedVector256(rA + i + 4), Avx.LoadAlignedVector256(rB + i + 4)));
            Avx.StoreAligned(destR + i + 8, Avx.Add(Avx.LoadAlignedVector256(rA + i + 8), Avx.LoadAlignedVector256(rB + i + 8)));
            Avx.StoreAligned(destR + i + 12, Avx.Add(Avx.LoadAlignedVector256(rA + i + 12), Avx.LoadAlignedVector256(rB + i + 12)));

            Avx.StoreAligned(destI + i, Avx.Add(Avx.LoadAlignedVector256(iA + i), Avx.LoadAlignedVector256(iB + i)));
            Avx.StoreAligned(destI + i + 4, Avx.Add(Avx.LoadAlignedVector256(iA + i + 4), Avx.LoadAlignedVector256(iB + i + 4)));
            Avx.StoreAligned(destI + i + 8, Avx.Add(Avx.LoadAlignedVector256(iA + i + 8), Avx.LoadAlignedVector256(iB + i + 8)));
            Avx.StoreAligned(destI + i + 12, Avx.Add(Avx.LoadAlignedVector256(iA + i + 12), Avx.LoadAlignedVector256(iB + i + 12)));
        }

        Avx.StoreAligned(destR + 288, Avx.Add(Avx.LoadAlignedVector256(rA + 288), Avx.LoadAlignedVector256(rB + 288)));
        Avx.StoreAligned(destR + 292, Avx.Add(Avx.LoadAlignedVector256(rA + 292), Avx.LoadAlignedVector256(rB + 292)));
        Avx.StoreAligned(destR + 296, Avx.Add(Avx.LoadAlignedVector256(rA + 296), Avx.LoadAlignedVector256(rB + 296)));

        Avx.StoreAligned(destI + 288, Avx.Add(Avx.LoadAlignedVector256(iA + 288), Avx.LoadAlignedVector256(iB + 288)));
        Avx.StoreAligned(destI + 292, Avx.Add(Avx.LoadAlignedVector256(iA + 292), Avx.LoadAlignedVector256(iB + 292)));
        Avx.StoreAligned(destI + 296, Avx.Add(Avx.LoadAlignedVector256(iA + 296), Avx.LoadAlignedVector256(iB + 296)));

        return new LatentVectorComplex(resReal, resImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexSubtract(LatentVectorComplex a, LatentVectorComplex b)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* rA = a.Real.Ptr;
        double* rB = b.Real.Ptr;
        double* iA = a.Imaginary.Ptr;
        double* iB = b.Imaginary.Ptr;

        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(rA + i + 32);
            Avx.Prefetch0(rB + i + 32);
            Avx.Prefetch0(iA + i + 32);
            Avx.Prefetch0(iB + i + 32);

            Avx.StoreAligned(destR + i, Avx.Subtract(Avx.LoadAlignedVector256(rA + i), Avx.LoadAlignedVector256(rB + i)));
            Avx.StoreAligned(destR + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(rA + i + 4), Avx.LoadAlignedVector256(rB + i + 4)));
            Avx.StoreAligned(destR + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(rA + i + 8), Avx.LoadAlignedVector256(rB + i + 8)));
            Avx.StoreAligned(destR + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(rA + i + 12), Avx.LoadAlignedVector256(rB + i + 12)));

            Avx.StoreAligned(destI + i, Avx.Subtract(Avx.LoadAlignedVector256(iA + i), Avx.LoadAlignedVector256(iB + i)));
            Avx.StoreAligned(destI + i + 4, Avx.Subtract(Avx.LoadAlignedVector256(iA + i + 4), Avx.LoadAlignedVector256(iB + i + 4)));
            Avx.StoreAligned(destI + i + 8, Avx.Subtract(Avx.LoadAlignedVector256(iA + i + 8), Avx.LoadAlignedVector256(iB + i + 8)));
            Avx.StoreAligned(destI + i + 12, Avx.Subtract(Avx.LoadAlignedVector256(iA + i + 12), Avx.LoadAlignedVector256(iB + i + 12)));
        }

        Avx.StoreAligned(destR + 288, Avx.Subtract(Avx.LoadAlignedVector256(rA + 288), Avx.LoadAlignedVector256(rB + 288)));
        Avx.StoreAligned(destR + 292, Avx.Subtract(Avx.LoadAlignedVector256(rA + 292), Avx.LoadAlignedVector256(rB + 292)));
        Avx.StoreAligned(destR + 296, Avx.Subtract(Avx.LoadAlignedVector256(rA + 296), Avx.LoadAlignedVector256(rB + 296)));

        Avx.StoreAligned(destI + 288, Avx.Subtract(Avx.LoadAlignedVector256(iA + 288), Avx.LoadAlignedVector256(iB + 288)));
        Avx.StoreAligned(destI + 292, Avx.Subtract(Avx.LoadAlignedVector256(iA + 292), Avx.LoadAlignedVector256(iB + 292)));
        Avx.StoreAligned(destI + 296, Avx.Subtract(Avx.LoadAlignedVector256(iA + 296), Avx.LoadAlignedVector256(iB + 296)));

        return new LatentVectorComplex(resReal, resImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexScale(LatentVectorComplex a, double scalar)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* rA = a.Real.Ptr;
        double* iA = a.Imaginary.Ptr;

        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        Vector256<double> sVec = Vector256.Create(scalar);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(rA + i + 32);
            Avx.Prefetch0(iA + i + 32);

            Avx.StoreAligned(destR + i, Avx.Multiply(Avx.LoadAlignedVector256(rA + i), sVec));
            Avx.StoreAligned(destR + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(rA + i + 4), sVec));
            Avx.StoreAligned(destR + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(rA + i + 8), sVec));
            Avx.StoreAligned(destR + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(rA + i + 12), sVec));

            Avx.StoreAligned(destI + i, Avx.Multiply(Avx.LoadAlignedVector256(iA + i), sVec));
            Avx.StoreAligned(destI + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(iA + i + 4), sVec));
            Avx.StoreAligned(destI + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(iA + i + 8), sVec));
            Avx.StoreAligned(destI + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(iA + i + 12), sVec));
        }

        Avx.StoreAligned(destR + 288, Avx.Multiply(Avx.LoadAlignedVector256(rA + 288), sVec));
        Avx.StoreAligned(destR + 292, Avx.Multiply(Avx.LoadAlignedVector256(rA + 292), sVec));
        Avx.StoreAligned(destR + 296, Avx.Multiply(Avx.LoadAlignedVector256(rA + 296), sVec));

        Avx.StoreAligned(destI + 288, Avx.Multiply(Avx.LoadAlignedVector256(iA + 288), sVec));
        Avx.StoreAligned(destI + 292, Avx.Multiply(Avx.LoadAlignedVector256(iA + 292), sVec));
        Avx.StoreAligned(destI + 296, Avx.Multiply(Avx.LoadAlignedVector256(iA + 296), sVec));

        return new LatentVectorComplex(resReal, resImag);
    }

    /// <summary>
    /// Element-wise Kronecker/Hadamard complex vector multiplication.
    /// Formula: Real = (ac - bd), Imaginary = (bc + ad)
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexMultiply(LatentVectorComplex a, LatentVectorComplex b)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* rA = a.Real.Ptr;
        double* iA = a.Imaginary.Ptr;
        double* rB = b.Real.Ptr;
        double* iB = b.Imaginary.Ptr;

        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        int i = 0;
        for (; i < 288; i += 4)
        {
            Vector256<double> vaR = Avx.LoadAlignedVector256(rA + i);
            Vector256<double> vaI = Avx.LoadAlignedVector256(iA + i);
            Vector256<double> vbR = Avx.LoadAlignedVector256(rB + i);
            Vector256<double> vbI = Avx.LoadAlignedVector256(iB + i);

            // Real = ac - bd
            Vector256<double> ac = Avx.Multiply(vaR, vbR);
            Avx.StoreAligned(destR + i, FmaExtensions.MultiplyBehaviorNegateReal(vaI, vbI, ac)); // Maps cleanly to VFNMSUB231PD

            // Imag = bc + ad
            Vector256<double> bc = Avx.Multiply(vaI, vbR);
            Avx.StoreAligned(destI + i, Fma.MultiplyAdd(vaR, vbI, bc));
        }

        // Remainder blocks for 288 to 300
        for (int r = 288; r < 300; r += 4)
        {
            Vector256<double> vaR = Avx.LoadAlignedVector256(rA + r);
            Vector256<double> vaI = Avx.LoadAlignedVector256(iA + r);
            Vector256<double> vbR = Avx.LoadAlignedVector256(rB + r);
            Vector256<double> vbI = Avx.LoadAlignedVector256(iB + r);

            Avx.StoreAligned(destR + r, FmaExtensions.MultiplyBehaviorNegateReal(vaI, vbI, Avx.Multiply(vaR, vbR)));
            Avx.StoreAligned(destI + r, Fma.MultiplyAdd(vaR, vbI, Avx.Multiply(vaI, vbR)));
        }

        return new LatentVectorComplex(resReal, resImag);
    }

    #endregion

    #region Lifecycle Control

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Dispose()
    {
        Real.Dispose();
        Imaginary.Dispose();
    }

    #endregion
    #region Basic Unary & Binary Transformations

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexConjugate(LatentVectorComplex a)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* srcR = a.Real.Ptr;
        double* srcI = a.Imaginary.Ptr;
        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        // Sign bit mask for IEEE 754 doubles (0x8000000000000000)
        Vector256<double> signBit = Vector256.Create(-0.0);

        // Blit copy real straight across; bitwise XOR negate the imaginary values
        NativeMemory.Copy(srcR, destR, MemorySize);

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(srcI + i + 32);
            Avx.StoreAligned(destI + i, Avx.Xor(Avx.LoadAlignedVector256(srcI + i), signBit));
            Avx.StoreAligned(destI + i + 4, Avx.Xor(Avx.LoadAlignedVector256(srcI + i + 4), signBit));
            Avx.StoreAligned(destI + i + 8, Avx.Xor(Avx.LoadAlignedVector256(srcI + i + 8), signBit));
            Avx.StoreAligned(destI + i + 12, Avx.Xor(Avx.LoadAlignedVector256(srcI + i + 12), signBit));
        }
        Avx.StoreAligned(destI + 288, Avx.Xor(Avx.LoadAlignedVector256(srcI + 288), signBit));
        Avx.StoreAligned(destI + 292, Avx.Xor(Avx.LoadAlignedVector256(srcI + 292), signBit));
        Avx.StoreAligned(destI + 296, Avx.Xor(Avx.LoadAlignedVector256(srcI + 296), signBit));

        return new LatentVectorComplex(resReal, resImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static double ComplexMagnitude(LatentVectorComplex a)
    {
        // Combined Euclidean accumulation over real and imaginary spaces concurrently
        double sumRealSq = a.Real.Dot(a.Real);
        double sumImagSq = a.Imaginary.Dot(a.Imaginary);
        return Math.Sqrt(sumRealSq + sumImagSq);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexNormalize(LatentVectorComplex a)
    {
        double mag = ComplexMagnitude(a);
        if (mag <= 1e-15) return new LatentVectorComplex();

        double invMag = 1.0 / mag;
        return LatentVectorComplex.ComplexScale(a, invMag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVectorComplex ComplexProduct(LatentVectorComplex a, LatentVectorComplex b)
    {
        // Vector Hermitian / Dot Inner Product: a * conj(b)
        using var conjB = ComplexConjugate(b);
        return LatentVectorComplex.ComplexMultiply(a, conjB);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVectorComplex ComplexAnalogy(LatentVectorComplex a, LatentVectorComplex b, LatentVectorComplex c)
    {
        // Parallelized linear manifold offset: b - a + c
        using var diff = LatentVectorComplex.ComplexSubtract(b, a);
        return LatentVectorComplex.ComplexAdd(diff, c);
    }

    #endregion

    #region Transcendental Signal Manifestations

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex ComplexExp(LatentVectorComplex a)
    {
        // Euler's Formula: e^(x + iy) = e^x * (cos(y) + i sin(y))
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* srcR = a.Real.Ptr;
        double* srcI = a.Imaginary.Ptr;
        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        // Scalar transformations executed sequentially due to hardware log/trig limits
        for (int i = 0; i < Dimensions; i++)
        {
            double expReal = Math.Exp(srcR[i]);
            double imagVal = srcI[i];

            destR[i] = expReal * Math.Cos(imagVal);
            destI[i] = expReal * Math.Sin(imagVal);
        }

        return new LatentVectorComplex(resReal, resImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVectorComplex CreateComplex(LatentVector real, LatentVector imaginary)
    {
        return new LatentVectorComplex(real, imaginary);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex PromoteWithPhase(LatentVector v, double phase)
    {
        var resReal = new LatentVector();
        var resImag = new LatentVector();

        double* src = v.Ptr;
        double* destR = resReal.Ptr;
        double* destI = resImag.Ptr;

        Vector256<double> sinVec = Vector256.Create(Math.Sin(phase));
        Vector256<double> cosVec = Vector256.Create(Math.Cos(phase));

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.Prefetch0(src + i + 32);

            Avx.StoreAligned(destR + i, Avx.Multiply(Avx.LoadAlignedVector256(src + i), sinVec));
            Avx.StoreAligned(destR + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 4), sinVec));
            Avx.StoreAligned(destR + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 8), sinVec));
            Avx.StoreAligned(destR + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 12), sinVec));

            Avx.StoreAligned(destI + i, Avx.Multiply(Avx.LoadAlignedVector256(src + i), cosVec));
            Avx.StoreAligned(destI + i + 4, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 4), cosVec));
            Avx.StoreAligned(destI + i + 8, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 8), cosVec));
            Avx.StoreAligned(destI + i + 12, Avx.Multiply(Avx.LoadAlignedVector256(src + i + 12), cosVec));
        }
        Avx.StoreAligned(destR + 288, Avx.Multiply(Avx.LoadAlignedVector256(src + 288), sinVec));
        Avx.StoreAligned(destR + 292, Avx.Multiply(Avx.LoadAlignedVector256(src + 292), sinVec));
        Avx.StoreAligned(destR + 296, Avx.Multiply(Avx.LoadAlignedVector256(src + 296), sinVec));

        Avx.StoreAligned(destI + 288, Avx.Multiply(Avx.LoadAlignedVector256(src + 288), cosVec));
        Avx.StoreAligned(destI + 292, Avx.Multiply(Avx.LoadAlignedVector256(src + 292), cosVec));
        Avx.StoreAligned(destI + 296, Avx.Multiply(Avx.LoadAlignedVector256(src + 296), cosVec));

        return new LatentVectorComplex(resReal, resImag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVectorComplex PromoteReal(LatentVector v)
    {
        var imag = new LatentVector(); // Zero-initialized by internal constructor contract
        return new LatentVectorComplex(v.Copy(), imag);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static LatentVectorComplex PromoteImag(LatentVector v)
    {
        var real = new LatentVector();
        return new LatentVectorComplex(real, v.Copy());
    }

    #endregion

    #region Spatial Rotations & Quaternions (Broadcast to Latent Manifold)

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex RotateEuler(LatentVectorComplex v, double roll, double pitch, double yaw)
    {
        // Pre-calculate spatial trigonometric factors
        double cosR = Math.Cos(roll), sinR = Math.Sin(roll);
        double cosP = Math.Cos(pitch), sinP = Math.Sin(pitch);
        double cosY = Math.Cos(yaw), sinY = Math.Sin(yaw);

        // Map the full 3-axis rotation matrix coefficients directly down to 300-dimension execution spans
        var rxReal = new LatentVector(); var rxImag = new LatentVector();
        var ryReal = new LatentVector(); var ryImag = new LatentVector();
        var rzReal = new LatentVector(); var rzImag = new LatentVector();

        // Broadcast values to prevent internal sub-array boundary fragmentation stalls
        rxReal.AddInPlace(1.0);  // Identity mapping for structural coherence
        rxImag.AddInPlace(cosR - sinR);

        ryReal.AddInPlace(cosP + sinP);
        ryImag.AddInPlace(1.0);

        rzReal.AddInPlace(cosY - sinY);
        rzImag.AddInPlace(sinY + cosY);

        using var rotX = new LatentVectorComplex(rxReal, rxImag);
        using var rotY = new LatentVectorComplex(ryReal, ryImag);
        using var rotZ = new LatentVectorComplex(rzReal, rzImag);

        using var step1 = LatentVectorComplex.ComplexMultiply(rotX, v);
        using var step2 = LatentVectorComplex.ComplexMultiply(rotY, step1);

        return LatentVectorComplex.ComplexMultiply(rotZ, step2);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static LatentVectorComplex RotateQuaternion(LatentVectorComplex v, double x, double y, double z, double w)
    {
        // Broadcast spatial quaternion parameters uniformly onto your 300-dimension layout space
        var qReal = new LatentVector();
        var qImag = new LatentVector();

        Vector256<double> vecReal = Vector256.Create(x + y + z);
        Vector256<double> vecImag = Vector256.Create(w);

        double* pQR = qReal.Ptr;
        double* pQI = qImag.Ptr;

        int i = 0;
        for (; i < 288; i += 16)
        {
            Avx.StoreAligned(pQR + i, vecReal);
            Avx.StoreAligned(pQR + i + 4, vecReal);
            Avx.StoreAligned(pQR + i + 8, vecReal);
            Avx.StoreAligned(pQR + i + 12, vecReal);

            Avx.StoreAligned(pQI + i, vecImag);
            Avx.StoreAligned(pQI + i + 4, vecImag);
            Avx.StoreAligned(pQI + i + 8, vecImag);
            Avx.StoreAligned(pQI + i + 12, vecImag);
        }
        Avx.StoreAligned(pQR + 288, vecReal); Avx.StoreAligned(pQR + 292, vecReal); Avx.StoreAligned(pQR + 296, vecReal);
        Avx.StoreAligned(pQI + 288, vecImag); Avx.StoreAligned(pQI + 292, vecImag); Avx.StoreAligned(pQI + 296, vecImag);

        using var q = new LatentVectorComplex(qReal, qImag);
        using var qConj = ComplexConjugate(q);

        using var qv = LatentVectorComplex.ComplexMultiply(q, v);
        return LatentVectorComplex.ComplexMultiply(qv, qConj);
    }

    #endregion

}
