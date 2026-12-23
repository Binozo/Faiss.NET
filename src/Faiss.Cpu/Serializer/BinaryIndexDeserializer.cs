using Faiss.Cpu.Interfaces;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;
using Faiss.Models;

namespace Faiss.Cpu.Serializer;

public static class BinaryIndexDeserializer
{
    public static T Read<T>(string filePath, IoFlags flags = IoFlags.None) where T : INativeBinaryIndex, IFromNativeBinaryIndexHandle<T>, ICpuBinaryIndex, ISerializableBinaryIndex
    {
        FaissErrorHandler.ThrowIfError(Native.faiss_read_index_binary_fname(filePath, (int)flags, out IntPtr ptr));

        return T.FromPointer(ptr);
    }

    public static T Read<T>(Stream stream, IoFlags flags = IoFlags.None) where T : INativeBinaryIndex, IFromNativeBinaryIndexHandle<T>, ICpuBinaryIndex, ISerializableBinaryIndex =>
        T.FromPointer(StreamIO.Read(stream, (IntPtr ioReader, out IntPtr index) => Native.faiss_read_index_binary_custom(ioReader, (int)flags, out index)));
}
