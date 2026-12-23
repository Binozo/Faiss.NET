using Faiss.Cpu.Interfaces;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;
using Faiss.Models;

namespace Faiss.Cpu.Serializer;

public static class IndexDeserializer
{
    public static T Read<T>(string filePath, IoFlags flags = IoFlags.None) where T : INativeIndex, IFromNativeIndexHandle<T>, ICpuFloatIndex, ISerializableFloatIndex
    {
        FaissErrorHandler.ThrowIfError(Native.faiss_read_index_fname(filePath, (int)flags, out IntPtr indexPtr));
        return T.FromPointer(indexPtr);
    }

    public static T Read<T>(Stream stream, IoFlags flags = IoFlags.None) where T : INativeIndex, IFromNativeIndexHandle<T>, ICpuFloatIndex, ISerializableFloatIndex =>
        T.FromPointer(StreamIO.Read(stream, (IntPtr ioReader, out IntPtr index) => Native.faiss_read_index_custom(ioReader, (int)flags, out index)));
}
