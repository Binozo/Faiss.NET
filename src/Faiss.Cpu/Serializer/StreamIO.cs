using System.Runtime.ExceptionServices;
using Faiss.Interop.Errors;
using Faiss.Interop.NativeMethods;

namespace Faiss.Cpu.Serializer;

internal static class StreamIO
{
    internal delegate int NativeWrite(IntPtr ioWriter);
    internal delegate int NativeRead(IntPtr ioReader, out IntPtr index);

    private const int ChunkSize = 1 << 20; // 1MB

    public static void Write(Stream stream, NativeWrite write)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ExceptionDispatchInfo? streamError = null;

        Native.CustomIoWriterCallback callback = (ptr, size, nitems) =>
        {
            try
            {
                WriteAll(stream, ptr, checked(size * nitems));
                return nitems;
            }
            catch (Exception exception)
            {
                streamError = ExceptionDispatchInfo.Capture(exception);
                return 0;
            }
        };

        FaissErrorHandler.ThrowIfError(Native.faiss_CustomIOWriter_new(out IntPtr ioWriter, callback));
        try
        {
            int error = write(ioWriter);
            streamError?.Throw();
            FaissErrorHandler.ThrowIfError(error);
        }
        finally
        {
            Native.faiss_CustomIOWriter_free(ioWriter);
            GC.KeepAlive(callback);
        }
    }

    public static IntPtr Read(Stream stream, NativeRead read)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ExceptionDispatchInfo? streamError = null;

        Native.CustomIoReaderCallback callback = (ptr, size, nitems) =>
        {
            try
            {
                nuint total = checked(size * nitems);
                return total == 0 ? 0 : ReadAll(stream, ptr, total) / size;
            }
            catch (Exception exception)
            {
                streamError = ExceptionDispatchInfo.Capture(exception);
                return 0;
            }
        };

        FaissErrorHandler.ThrowIfError(Native.faiss_CustomIOReader_new(out IntPtr ioReader, callback));
        try
        {
            int error = read(ioReader, out IntPtr index);
            streamError?.Throw();
            FaissErrorHandler.ThrowIfError(error);
            return index;
        }
        finally
        {
            Native.faiss_CustomIOReader_free(ioReader);
            GC.KeepAlive(callback);
        }
    }

    private static unsafe void WriteAll(Stream stream, IntPtr source, nuint length)
    {
        for (nuint offset = 0; offset < length;)
        {
            int count = (int)nuint.Min(length - offset, ChunkSize);
            stream.Write(new ReadOnlySpan<byte>((byte*)source + offset, count));
            offset += (nuint)count;
        }
    }

    private static unsafe nuint ReadAll(Stream stream, IntPtr destination, nuint length)
    {
        nuint offset = 0;
        while (offset < length)
        {
            int count = (int)nuint.Min(length - offset, ChunkSize);
            int read = stream.Read(new Span<byte>((byte*)destination + offset, count));
            if (read == 0)
                break;

            offset += (nuint)read;
        }

        return offset;
    }
}
