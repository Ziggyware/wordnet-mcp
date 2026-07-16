namespace WordNetMcp;

public unsafe readonly record struct VectorBufferPointer
{
    private readonly UIntPtr _ptr;

    public VectorBufferPointer(double* ptr)
    {
        _ptr = (UIntPtr)ptr;
    }

    // Readonly property is fully legal and optimized away by the JIT compiler
    public double* Ptr => (double*)_ptr.ToPointer();

    // Explicit conversions to eliminate structural friction in your hot paths
    public static implicit operator double*(VectorBufferPointer wrapper) => wrapper.Ptr;
    public static implicit operator VectorBufferPointer(double* ptr) => new(ptr);
}
