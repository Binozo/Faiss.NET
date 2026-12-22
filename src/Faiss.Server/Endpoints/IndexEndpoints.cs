using System.ComponentModel.DataAnnotations;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using Faiss.Server.Exceptions;
using Faiss.Server.Models;
using Faiss.Server.Services;
using Microsoft.AspNetCore.Http.HttpResults;
using Microsoft.AspNetCore.Http.Json;
using Microsoft.Extensions.Options;
using Microsoft.Extensions.Validation;

namespace Faiss.Server.Endpoints;

public static class IndexEndpoints
{
    public static void MapIndexEndpoints(this IEndpointRouteBuilder endpoints)
    {
        var group = endpoints.MapGroup("/api/v1/indexes").WithTags("Indexes");

        group.MapGet("/", ListIndexes);
        group.MapPost("/", CreateIndex);

        var index = group.MapGroup("/{indexId:guid}");
        index.MapGet("/", GetIndex);
        index.MapDelete("/", DeleteIndex);

        var vectors = index.MapGroup("/vectors").WithTags("Vectors");
        vectors.MapPost("/", AddVectors);
    }

    static Ok<IReadOnlyList<IndexResponse>> ListIndexes(IndexManager manager)
        => TypedResults.Ok<IReadOnlyList<IndexResponse>>([
            .. manager.List().Select(x => new IndexResponse
            {
                Id = x.Id,
                Kind = x.Info.IndexKind,
                FactoryString = x.Info.FactoryString,
                Dimension = x.Info.Dimension,
                MetricType = x.Info.MetricType,
                Capabilities = x.Info.Capabilities,
                NTotal = x.Stats.NTotal,
                IsTrained = x.Stats.IsTrained,
            })
        ]);

    static Ok<IndexResponse> CreateIndex(CreateIndexRequest createIndexRequest, IndexManager manager, CancellationToken cancellationToken)
    {
        var createdIndex = manager.Create(createIndexRequest.Description, createIndexRequest.Dimension, createIndexRequest.Kind);
        return TypedResults.Ok(IndexResponse.FromSnapshot(createdIndex));
    }

    static Results<Ok<IndexResponse>, NotFound> GetIndex(Guid indexId, IndexManager manager) => manager.GetById(indexId) switch
    {
        { } indexSnapshot => TypedResults.Ok(IndexResponse.FromSnapshot(indexSnapshot)),
        null => TypedResults.NotFound()
    };

    static Results<NoContent, NotFound> DeleteIndex(Guid indexId, IndexManager manager) => manager.RemoveById(indexId) switch
    {
        true => TypedResults.NoContent(),
        false => TypedResults.NotFound()
    };

    static async Task<Results<Ok, NoContent, NotFound, ValidationProblem, ProblemHttpResult>> AddVectors(Guid indexId, HttpRequest httpRequest, IndexManager manager, CancellationToken cancellationToken)
    {
        if (!httpRequest.HasJsonContentType())
            return TypedResults.Problem("Expected application/json.", statusCode: StatusCodes.Status415UnsupportedMediaType);

        if (manager.GetById(indexId) is not { } snapshot)
            return TypedResults.NotFound();

        try
        {
            switch (snapshot.Info.IndexKind)
            {
                case IndexKind.Float:
                    var (floatAddRequest, floatErrors) = await ReadValidatedAsync<AddFloatVectorsRequest>(httpRequest, cancellationToken);
                    if(floatAddRequest is null)
                        return TypedResults.Problem("Request body is required.", statusCode: StatusCodes.Status400BadRequest);
                    if (floatErrors is not null)
                        return TypedResults.ValidationProblem(floatErrors);

                    manager.Write(indexId, w => w.Add(floatAddRequest.Vectors));
                    return TypedResults.NoContent();
                case IndexKind.Binary:
                    var (binaryAddRequest, binaryErrors) = await ReadValidatedAsync<AddBinaryVectorsRequest>(httpRequest, cancellationToken);
                    if(binaryAddRequest is null)
                        return TypedResults.Problem("Request body is required.", statusCode: StatusCodes.Status400BadRequest);
                    if (binaryErrors is not null)
                        return TypedResults.ValidationProblem(binaryErrors);

                    manager.Write(indexId, w => w.Add(binaryAddRequest.Vectors));
                    return TypedResults.NoContent();
            }
        }
        catch (JsonException)
        {
            return TypedResults.Problem("Request body is not valid JSON for this index.", statusCode: StatusCodes.Status400BadRequest);
        }
        catch (IndexCapabilityException ex)
        {
            return TypedResults.Problem(ex.Message, statusCode: StatusCodes.Status422UnprocessableEntity);
        }
        catch (IndexNotTrainedException ex)
        {
            return TypedResults.Problem(ex.Message, statusCode: StatusCodes.Status409Conflict);
        }
        catch (ArgumentException ex)
        {
            return TypedResults.Problem(ex.Message , statusCode: StatusCodes.Status400BadRequest);
        }

        return TypedResults.Ok();
    }

    private static async Task<(T? Body, IDictionary<string, string[]>? Errors)> ReadValidatedAsync<T>(HttpRequest request, CancellationToken cancellationToken)
        where T : class
    {
        var services = request.HttpContext.RequestServices;
        var jsonOptions = services.GetRequiredService<IOptions<JsonOptions>>().Value.SerializerOptions;

        var body = await request.ReadFromJsonAsync((JsonTypeInfo<T>)jsonOptions.GetTypeInfo(typeof(T)), cancellationToken);
        if (body is null)
            return (null, null);

#pragma warning disable ASP0029
        var validationOptions = services.GetRequiredService<IOptions<ValidationOptions>>().Value;
        if (!validationOptions.TryGetValidatableTypeInfo(typeof(T), out var typeInfo))
            throw new InvalidOperationException($"{typeof(T).Name} has no generated validation; annotate it with [ValidatableType].");

        var context = new ValidateContext
        {
            ValidationOptions = validationOptions,
            ValidationContext = new ValidationContext(body, typeof(T).Name, services, items: null),
        };
        await typeInfo.ValidateAsync(body, context, cancellationToken);

        return (body, context.ValidationErrors is { Count: > 0 } errors ? errors : null);
#pragma warning restore ASP0029
    }
}