using Microsoft.AspNetCore.Diagnostics;

namespace Faiss.Server.Exceptions;

sealed class ClientErrorExceptionHandler(IProblemDetailsService problemDetails) : IExceptionHandler
{
    public ValueTask<bool> TryHandleAsync(HttpContext ctx, Exception ex, CancellationToken cancellationToken)
    {
        int? status = ex switch
        {
            IndexNotFoundException       => 404,
            IndexKindMismatchException or InvalidIndexDescriptionException => 400,
            IndexCapabilityException     => 422,
            IndexNotTrainedException or IndexAlreadyTrainedException => 409,
            ArgumentException            => 400,
            BadHttpRequestException bad  => bad.StatusCode,
            _                            => null,
        };
        if (status is null) return ValueTask.FromResult(false);

        ctx.Response.StatusCode = status.Value;
        return problemDetails.TryWriteAsync(new ProblemDetailsContext
        {
            HttpContext = ctx,
            Exception = ex,
            ProblemDetails = { Status = status, Detail = ex.Message },
        });
    }
}